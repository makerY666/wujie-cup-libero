"""Stateful manipulation program driven by JPEGs and proprioception."""

from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .instructions import Reference, parse_instruction, prohibits_motion
from .jpeg import CAMERAS, decode_views, read_pose, valid_action
from .model_fallback import ModelFallback
from .rgb_geometry import downward, quaternion_matrix, quaternion_product, rotation_error, wrist_camera
from .rgb_vision import Detection, Library, SearchImage, select


DIRECTIONS = {"front": (1., 0.), "back": (-1., 0.), "left": (0., -1.), "right": (0., 1.)}
DRAWERS = {"top": "drawer_top", "center": "drawer_middle", "bottom": "drawer_bottom",
           "": "drawer_middle"}
SCAN_OFFSETS = ((0., 0.), (.037, .045), (-.03, -.047))
# One-step displacement response fitted to the three public practice traces.
SERVO_MEMORY = np.array([.57, .51, .53])
SERVO_INPUT = np.array([.0053, .0064, .0063])
QUICK_PAIRS = {("bowl", "place_on", "plate"), ("soup", "place_in", "basket"),
               ("sauce", "place_in", "basket")}
CANS = {"soup", "sauce"}


def servo_command(error, velocity, speed):
    return np.clip((.58 * error - SERVO_MEMORY * velocity) / SERVO_INPUT, -speed, speed)


@dataclass
class Frame:
    raw: dict
    position: np.ndarray
    quaternion: np.ndarray
    aperture: float
    velocity: np.ndarray

    @cached_property
    def views(self):
        return decode_views(self.raw)

    @cached_property
    def wrist(self):
        return wrist_camera(self.position, self.quaternion)

    @cached_property
    def searches(self):
        return {name: SearchImage(image) for name, image in self.views.items()}


class Manipulation:
    def __init__(self, config, library=None):
        self.library = Library() if library is None else library
        self.model = ModelFallback(config)
        options = config.get("agent", {})
        self.max_retries = min(2, max(0, int(options.get("grasp_retries", 2))))
        self.max_scans = min(2, max(0, int(options.get("view_retries", 2))))
        self.fast_pick_place = options.get("fast_pick_place", False) is True
        self.reset({})

    def reset(self, goal):
        instruction = goal.get("instruction", "")
        self.instruction = instruction[:2000] if isinstance(instruction, str) else ""
        budget = goal.get("max_steps", 600)
        self.budget = int(budget) if type(budget) is int and budget > 0 else 600
        self.steps = self.attempts = self.completed = 0
        self.gripper = -1.
        self.failed = ""
        self.profile = None
        self.surface = None
        self.program = None
        self.finished = False
        self.events = []
        self.previous_position = None
        self.model.reset()

    def log(self, event, **fields):
        if len(self.events) < 120:
            self.events.append(dict(step=self.steps, event=event, **fields))

    def idle(self):
        return [0., 0., 0., 0., 0., 0., self.gripper]

    def act(self, observation):
        if self.finished or self.steps >= self.budget:
            return self.idle()
        self.steps += 1
        try:
            pose = read_pose(observation)
        except (KeyError, TypeError, ValueError, OverflowError):
            self.previous_position = None
            self.log("invalid_observation")
            return self.idle()
        if observation.get("last_action_valid") is False:
            self.previous_position = None
            self.log("previous_action_invalid")
            return self.idle()
        position = pose[0]
        velocity = position - self.previous_position if self.previous_position is not None else np.zeros(3)
        self.previous_position = position
        frame = Frame(observation, *pose, velocity)
        if self.program is None:
            self.program = self.run()
            next(self.program)
        try:
            action = self.program.send(frame)
        except StopIteration:
            self.finished = True
            return self.idle()
        if valid_action(action):
            self.gripper = float(action[-1])
            return action
        self.failed = "action_guard"
        self.finished = True
        return self.idle()

    def action(self, delta, angle, grip, speed=1.):
        return np.r_[np.clip(delta * 32, -speed, speed),
                     np.clip(angle * 1.8, -.6, .6), grip].tolist()

    def in_workspace(self, point):
        return (np.isfinite(point).all() and -.63 <= point[0] <= .43
                and abs(point[1]) <= .60 and self.surface + .005 <= point[2] <= self.surface + .63)

    def move(self, frame, point, grip, yaw=0., tolerance=.006, limit=50, speed=1.,
             contact=False, orientation=None, rotation_tolerance=.075, fast=False, gate=None,
             clearance=None, observe_on_approach=None, open_on_approach=None):
        if not self.in_workspace(point):
            self.log("outside_workspace", point=point.tolist())
            return frame, False
        target_rotation = downward(yaw) if orientation is None else orientation
        last = frame.position
        stationary = 0
        for _ in range(limit):
            error = point - frame.position
            angle = rotation_error(target_rotation, frame.quaternion)
            heading_error = np.linalg.norm(angle)
            if observe_on_approach is not None and observe_on_approach(frame, error, heading_error):
                return frame, True
            arrived = np.linalg.norm(error) < tolerance and heading_error < rotation_tolerance
            if (clearance is not None and frame.position[2] >= clearance
                    and np.linalg.norm(error[:2]) < .015 and heading_error < .13):
                return frame, True
            if arrived and (not fast or np.linalg.norm(frame.velocity) < .010):
                return frame, True
            if open_on_approach is not None and open_on_approach(frame, error, heading_error):
                grip = -1.
            step_speed = speed
            if gate is not None:
                radius, altitude, entry_speed = gate
                if np.max(np.abs(error[:2])) > radius:
                    error[2] = max(point[2], altitude) - frame.position[2]
                elif frame.position[2] - point[2] < .044:
                    step_speed = entry_speed
            command = self.action(error, angle, grip, step_speed)
            if fast:
                translation = servo_command(error, frame.velocity, step_speed)
                if gate is not None and frame.position[2] < point[2] + .028:
                    translation[2] = command[2]
                command[:3] = translation.tolist()
            frame = yield command
            stationary = stationary + 1 if np.linalg.norm(frame.position - last) < .00045 else 0
            last = frame.position
            if stationary >= 9 and (contact or np.linalg.norm(angle) < .12):
                if (contact and np.linalg.norm(point - frame.position) <= tolerance * 1.4
                        and np.linalg.norm(rotation_error(target_rotation, frame.quaternion)) < rotation_tolerance):
                    return frame, True
                break
        self.log("move_stalled", point=point.tolist(), actual=frame.position.tolist(),
                 rotation_error=round(float(np.linalg.norm(rotation_error(target_rotation, frame.quaternion))), 3))
        return frame, False

    def hold(self, frame, gripper, count):
        for _ in range(count):
            frame = yield [0., 0., 0., 0., 0., 0., gripper]
        return frame

    def close_pick(self, frame, fast):
        if not fast:
            return (yield from self.hold(frame, 1., 13))
        stable = 0
        previous = frame.aperture
        for elapsed in range(1, 14):
            frame = yield [0., 0., 0., 0., 0., 0., 1.]
            stable = stable + 1 if abs(frame.aperture - previous) < .0011 else 0
            previous = frame.aperture
            if elapsed >= 6 and stable >= 2 and .032 < frame.aperture < .074:
                break
        self.log("close_settled", steps=elapsed, aperture=frame.aperture)
        return frame

    def drive(self, frame, direction, distance, height, grip, orientation, tolerance, segment_length,
              min_aperture=0., contact_tolerance=None):
        origin = frame.position.copy()
        count = max(1, int(np.ceil(distance / segment_length)))

        def segment_done(view, error, heading):
            if view.aperture < min_aperture:
                return True
            if contact_tolerance is None or heading >= .16:
                return False
            lateral, vertical = contact_tolerance
            axial = error[:2] @ direction
            return (abs(axial) < tolerance and abs(error[2]) < vertical
                    and np.linalg.norm(error[:2] - axial * direction) < lateral)

        check = segment_done if min_aperture or contact_tolerance is not None else None
        for segment in range(1, count + 1):
            point = np.r_[origin[:2] + direction * (distance * segment / count), height]
            frame, reached = yield from self.move(frame, point, grip, tolerance=tolerance,
                                                   limit=40, speed=.64, contact=True, orientation=orientation,
                                                   observe_on_approach=check)
            if min_aperture and frame.aperture < min_aperture:
                break
            progress = float((frame.position[:2] - origin[:2]) @ direction)
            if not reached and (height + .03 < frame.position[2]
                                or distance * segment / count - progress > .027):
                break
        return frame

    def camera_matches(self, frame, kind, predicted=None, rail=None, multiple=False):
        search = frame.searches.get(CAMERAS[0])
        return self.library.external(search, kind, self.profile, predicted, rail, multiple) if search else []

    def visible(self, frame, reference, excluded=(), choose_any=False):
        if reference is None:
            return None
        kind = DRAWERS.get(reference.location, "") if reference.kind == "drawer" else reference.kind
        candidates = self.camera_matches(frame, kind)
        if reference.near:
            landmark = select(self.camera_matches(frame, reference.near), Reference(reference.near))
            return select(candidates, reference, (landmark,), excluded) if landmark is not None else None
        if reference.between:
            first, second = [self.camera_matches(frame, item) for item in reference.between]
            selections = []
            for before in first[:4]:
                for after in second[:4]:
                    source = select(candidates, reference, (before, after), excluded)
                    if source is None:
                        continue
                    midpoint = (before.position[:2] + after.position[:2]) / 2
                    error = np.linalg.norm(source.position[:2] - midpoint)
                    if error < .09:
                        selections.append((error + .36 * (before.cost + after.cost + source.cost), source))
            return min(selections, key=lambda pair: pair[0])[1] if selections else None
        if choose_any:
            return next((item for item in candidates if all(np.linalg.norm(item.position[:2] - point[:2]) > .055
                                                            for point in excluded)), None)
        selected = select(candidates, reference, excluded=excluded)
        if (selected is not None or kind not in CANS or reference.location):
            return selected
        remaining = [item for item in candidates
                     if all(np.linalg.norm(item.position[:2] - point[:2]) > .055 for point in excluded)]
        if len(remaining) < 2 or remaining[0].cost > .12:
            return None
        self.log("stereo_check_needed", label=kind, gap=round(remaining[1].cost - remaining[0].cost, 6))
        return replace(remaining[0], needs_stereo=True)

    def model_detect(self, frame, reference, prediction=None, allow_planar=True):
        if reference is None or len(frame.views) != 2:
            return None
        regions = self.model.locate(self.instruction, reference, frame.raw)
        if not regions:
            return None
        label = DRAWERS.get(reference.location, "drawer_middle") if reference.kind == "drawer" else reference.kind
        result = self.library.region_detection(label, regions, self.profile, frame.wrist, prediction)
        if not allow_planar and result is not None and not result.stereo:
            return None
        return result

    def observe(self, frame, reference, excluded=(), choose_any=False):
        detection = self.visible(frame, reference, excluded, choose_any)
        if detection is None:
            detection = self.model_detect(frame, reference)
        if detection is not None and any(np.linalg.norm(detection.position[:2] - point[:2]) <= .055
                                         for point in excluded):
            return None
        if detection is not None:
            self.log("target", label=detection.label, point=detection.position.tolist(),
                     score=round(detection.cost, 3))
        return detection

    def inspect(self, frame, reference, candidate, grip, carrying_height=0., yaw=0., fast=False,
                landing_offset=None, view_offsets=SCAN_OFFSETS):
        center = candidate.position
        offset = (quaternion_matrix(downward(yaw)) @ [.05, 0., 0.])[:2]
        scans = view_offsets
        if grip > 0 and candidate.label in ("basket", "tray"):
            oblique_scans = ((-.041, 0.), (-.048, .036), (-.031, -.036))
            scans = oblique_scans if candidate.label == "basket" else (SCAN_OFFSETS[0], *oblique_scans[1:])
        shortcut = None
        if fast and self.max_scans > 0:
            if grip < 0 and candidate.label in CANS and not candidate.needs_stereo:
                shortcut = (.039, 0.)
            elif grip > 0 and candidate.label == "basket" and landing_offset is not None:
                shortcut = (-.012, .65 * landing_offset[1])
        if shortcut is not None:
            scans = (shortcut, *scans)
        for index, (dx, dy) in enumerate(scans[:1 + self.max_scans]):
            quick = fast and (index == 0 or (shortcut is not None and index == 1))
            using_shortcut = shortcut is not None and index == 0
            clearance = (.079 if candidate.label == "basket" else .097) if quick else .155
            height = max(center[2] + clearance, self.surface + (.14 if quick else .175), carrying_height)
            viewpoint = np.r_[center[:2] - offset + [dx, dy], height]
            early_result = None
            checks = 0

            def observe_on_approach(view, error, heading_error):
                nonlocal early_result, checks
                if (checks >= 2 or np.max(np.abs(error[:2])) >= .022 or not -.033 < error[2] < .007
                        or heading_error >= .095 or np.linalg.norm(view.velocity) >= .018):
                    return False
                checks += 1
                match = self.confirm_wrist(view, candidate)
                limit = .111 if using_shortcut else .123 if candidate.label == "basket" else .10
                if (match is None or not match.stereo or match.cost >= limit
                        or np.linalg.norm(match.position[:2] - center[:2]) >= .035):
                    return False
                early_result = match
                return True

            moving = quick and candidate.label in ("soup", "sauce", "basket")
            frame, reached = yield from self.move(frame, viewpoint, grip, yaw=yaw, tolerance=.009, fast=quick,
                                                   observe_on_approach=observe_on_approach if moving else None)
            if not reached:
                continue
            result = early_result or self.confirm_wrist(frame, candidate)
            if using_shortcut and (result is None or not result.stereo or result.cost >= .111):
                continue
            if result is None:
                result = self.model_detect(frame, reference, center, allow_planar=False)
            if result is not None:
                self.log("confirmed", label=result.label, point=result.position.tolist(),
                         score=round(result.cost, 3), stereo=result.stereo, in_motion=early_result is not None)
                return frame, result
        self.log("unconfirmed", label=candidate.label)
        return frame, None

    def confirm_wrist(self, frame, candidate, measure_height=False):
        search = frame.searches.get(CAMERAS[1])
        if search is None:
            return None
        result = self.library.confirm(search, candidate, self.profile, frame.wrist, measure_height=measure_height)
        if candidate.needs_stereo and (result is None or not result.stereo):
            return None
        return result

    def stack_pair(self, frame, skill, excluded=()):
        candidates = self.camera_matches(frame, skill.source.kind, multiple=True)
        source = select(candidates, skill.source, excluded=excluded)
        if source is None:
            return None, None
        target = select(candidates, skill.target)
        if target is None or np.linalg.norm(target.position[:2] - source.position[:2]) < .055:
            return None, None
        if len(candidates) < 3 and "center" in (skill.source.location, skill.target.location):
            return None, None
        self.log("stack_pair", source=source.position.tolist(), target=target.position.tolist())
        return source, target

    def pickup(self, frame, reference, candidate, carry, slide=False, stack_support=None, fast=False,
               short_bowl_lift=False):
        for attempt in range(1 + self.max_retries):
            quick = fast and attempt == 0
            if attempt:
                recent = self.camera_matches(frame, candidate.label, candidate.position)
                if recent:
                    candidate = min(recent, key=lambda item: np.linalg.norm(item.position - candidate.position))
            frame, confirmed = yield from self.inspect(frame, reference, candidate, -1., fast=quick)
            if confirmed is None:
                if attempt == 0:
                    break
                continue
            grasp = confirmed.position.copy()
            label = confirmed.label
            yaw = (0., .42, -.38)[attempt]
            if label in ("bowl", "ramekin"):
                offset = float(np.clip(min(confirmed.span[:2]) / 2 - .013, .022, .052))
                grasp[2] -= (.014, .010, .017)[attempt]
                if stack_support is not None:
                    direction = self.stack_grasp_direction(confirmed, stack_support, offset, attempt)
                    grasp[:2] += direction * offset
                    yaw = np.pi / 2 if abs(direction[0]) > .5 else 0.
                else:
                    yaw = 0.
                    grasp[1] += (-offset, offset, -offset + .006)[attempt]
            elif label in ("soup", "sauce"):
                grasp[2] -= (.027, .019, .035)[attempt]
            elif label == "plate":
                grasp[1] -= min(.055, confirmed.span[1] * .35)
                grasp[2] -= .004
                yaw = 0.
            else:
                grasp[2] -= min(.029, max(.006, confirmed.span[2] * .38))
            grasp[2] = max(self.surface + .014, grasp[2])
            hover = np.r_[grasp[:2], max(grasp[2] + .095, self.surface + .15)]
            if quick:
                gate = (.012, confirmed.position[2] + .052, .68)
                frame, positioned = yield from self.move(frame, grasp, -1., yaw=yaw, tolerance=.0045,
                                                          limit=43, fast=True, gate=gate)
            else:
                frame, positioned = yield from self.move(frame, hover, -1., yaw=yaw)
                if not positioned:
                    continue
                frame, positioned = yield from self.move(frame, grasp, -1., yaw=yaw, tolerance=.0045,
                                                          limit=40, speed=.68)
            if stack_support is not None and not positioned:
                positioned = (np.linalg.norm(frame.position - grasp) <= .013
                              and np.linalg.norm(rotation_error(downward(yaw), frame.quaternion)) < .065)
            self.log("grasp", label=label, point=grasp.tolist(), reached=positioned)
            if not positioned:
                frame, _ = yield from self.move(frame, hover, -1., yaw=yaw)
                continue
            self.attempts += 1
            frame = yield from self.close_pick(frame, quick)
            lift = grasp + [0., 0., .004] if slide else np.r_[grasp[:2], carry]
            if quick:
                lift[2] = max(lift[2], grasp[2] + .073)
                threshold = grasp[2] + .064
            elif short_bowl_lift and attempt == 0:
                carried_below = max(.012, confirmed.span[2] + grasp[2] - confirmed.position[2])
                threshold = max(self.surface + .115, confirmed.position[2] + carried_below + .020)
            else:
                threshold = None
            frame, lifted = yield from self.move(frame, lift, 1., yaw=yaw, tolerance=.007 if not slide else .003,
                                                  fast=quick, clearance=threshold)
            if lifted and frame.aperture > .0032:
                if stack_support is not None and self.support_shifted(frame, stack_support):
                    self.log("stack_support_moved")
                    frame, _ = yield from self.move(frame, grasp + [0., 0., .016], 1.,
                                                     yaw=yaw, speed=.65, tolerance=.011)
                    frame = yield from self.hold(frame, -1., 13)
                    frame, _ = yield from self.move(frame, hover, -1., yaw=yaw)
                    latest = self.camera_matches(frame, stack_support.label, stack_support.position)
                    if not latest:
                        return frame, None
                    relocated = min(latest, key=lambda hit: np.linalg.norm(hit.position - stack_support.position))
                    if np.linalg.norm(relocated.position[:2] - stack_support.position[:2]) > .053:
                        return frame, None
                    stack_support = relocated
                    continue
                yield_offset = grasp[:2] - confirmed.position[:2]
                return frame, (confirmed, yield_offset, float(grasp[2]), yaw)
            self.log("empty_grasp", aperture=frame.aperture)
            frame = yield from self.hold(frame, -1., 9)
            frame, _ = yield from self.move(frame, hover, -1., yaw=yaw)
        return frame, None

    def support_shifted(self, frame, support):
        hits = self.camera_matches(frame, support.label, support.position)
        if not hits or any(np.linalg.norm(hit.position[:2] - support.position[:2]) < .037 for hit in hits):
            return False
        return any(.037 < np.linalg.norm(hit.position[:2] - support.position[:2]) <= .095
                   and hit.cost < min(.095, support.cost + .004) for hit in hits)

    def stack_grasp_direction(self, source, support, offset, attempt):
        directions = np.array([[0., -1.], [-1., 0.], [0., 1.], [1., 0.]])
        points = source.position[:2] + directions * offset
        jaws = points[:, None, :] + directions[:, None, :] * np.array([-.037, 0., .037])[None, :, None]
        clearance = np.min(np.linalg.norm(jaws - support.position[None, None, :2], axis=2), axis=1)
        protected = min(.108, .67 * float(min(support.span[:2])))
        wrist_reach = np.maximum(0., points[:, 0] - .089)
        rotation_cost = np.maximum(0., source.position[0] - .089) * np.abs(directions[:, 1])
        support_risk = np.maximum(0., float(min(support.span[:2])) * .54 - clearance)
        preference = (np.minimum(clearance, protected) - 5.5 * support_risk
                      - 2.7 * wrist_reach - 6.5 * rotation_cost
                      + [.013, 0., -.002, -.029])
        return directions[np.argsort(-preference, kind="stable")[attempt]]

    def place(self, frame, skill, source, target, offset, more=False):
        quick = self.fast_pick_place and (source.label, skill.operation, target.label) in QUICK_PAIRS
        carry = max(source.position[2] + .125, target.position[2] + .113, self.surface + .182)
        if skill.operation == "stack":
            carry = max(carry, self.surface + .274)
        stack_support = target if skill.operation == "stack" and source.label == "bowl" else None
        # Thin rims are sensitive to the wrist trajectory and the full closing time.
        quick_pickup = quick and source.label != "bowl"
        frame, picked = yield from self.pickup(frame, skill.source, source, carry,
                                               stack_support=stack_support, fast=quick_pickup,
                                               short_bowl_lift=quick and source.label == "bowl")
        if picked is None:
            return frame, False
        confirmed_source, grasp_offset, grasp_height, yaw = picked
        if source.label == "bowl" and grasp_offset[1] > 0:
            # An opposite-rim grasp uses the elevated waypoint before descending.
            quick = False
        safe_carry = carry
        if quick:
            margin = .081 if target.label == "basket" else .075
            carry = max(source.position[2] + .071, target.position[2] + margin, self.surface + .145)
        landing_offset = grasp_offset + offset
        frame, confirmed_target = yield from self.inspect(frame, skill.target, target, 1., carry, yaw,
                                                         fast=quick, landing_offset=landing_offset)
        if confirmed_target is None:
            return frame, False
        release = confirmed_target.position.copy()
        release[:2] += landing_offset
        carried_below = max(.012, confirmed_source.span[2] + grasp_height - confirmed_source.position[2])
        raised_drop = False
        if confirmed_target.label == "basket":
            drop_height = .026 if confirmed_source.label == "sauce" else .024
            raised_drop = quick and confirmed_target.stereo and confirmed_target.cost < .105
            if raised_drop:
                # The bottom of the held can must pass the rim inside the opening.
                drop_height = max(drop_height, min(.047, carried_below - .012))
            release[2] += drop_height
        elif confirmed_target.label == "tray":
            release[2] += carried_below + .013
        else:
            release[2] += carried_below + (.012 if skill.operation == "stack" else .009)
            if stack_support is not None:
                release[2] += .023
        above = np.r_[release[:2], max(carry, release[2] + .068)]
        if frame.aperture <= .0032:
            return frame, False
        opening_step = None

        def open_on_approach(view, error, heading_error):
            nonlocal opening_step
            if opening_step is not None:
                return True
            half_opening = (.43 * confirmed_target.span[:2] - .38 * min(confirmed_source.span[:2]) - .004)
            center_error = view.position[:2] - grasp_offset - confirmed_target.position[:2]
            centered = np.all(np.abs(center_error) + 2 * np.abs(view.velocity[:2]) < half_opening)
            height = confirmed_target.position[2] + min(.084, carried_below + .020)
            if (centered and np.max(np.abs(error[:2])) < .011 and heading_error < .075
                    and view.position[2] <= height and .032 < view.aperture < .074):
                opening_step = self.steps
                self.log("opening_over_basket", point=view.position.tolist())
            return opening_step is not None

        reached = False
        if quick:
            gate = (.015, max(release[2] + .041, confirmed_target.position[2] + carried_below + .016), .72)
            frame, reached = yield from self.move(frame, release, 1., yaw=yaw, tolerance=.006,
                                                   limit=41, fast=True, gate=gate,
                                                   open_on_approach=open_on_approach if raised_drop else None)
        if not reached and opening_step is None:
            fallback = np.r_[above[:2], max(above[2], safe_carry)]
            frame, reached = yield from self.move(frame, fallback, 1., yaw=yaw)
            if not reached or frame.aperture <= .0032:
                return frame, False
            frame, reached = yield from self.move(frame, release, 1., yaw=yaw, tolerance=.006,
                                                   limit=42, speed=.72)
        self.log("release", label=target.label, point=release.tolist(), reached=reached,
                 aperture=frame.aperture)
        if not reached and np.linalg.norm(frame.position - release) > .017:
            return frame, False
        elapsed = 0 if opening_step is None else self.steps - opening_step
        hold_steps = 10 if quick and more else 13
        frame = yield from self.hold(frame, -1., max(0, hold_steps - elapsed))
        if quick and more and confirmed_target.label == "basket":
            retreat_height = (max(confirmed_target.position[2] + .065, release[2] + .012)
                              if raised_drop else above[2] - .023)
            frame, _ = yield from self.move(frame, above, -1., yaw=yaw, fast=True,
                                             clearance=retreat_height)
        else:
            frame, _ = yield from self.move(frame, above, -1., yaw=yaw, fast=quick)
        if skill.operation == "stack":
            return (yield from self.verify_stack(frame, confirmed_source, confirmed_target, yaw))
        return frame, frame.aperture > .025

    def verify_stack(self, frame, source, support, yaw):
        high = support.position + np.array([0., 0., max(.02, .56 * source.span[2])])
        wrist_offset = (quaternion_matrix(downward(yaw)) @ [.05, 0., 0.])[:2]
        viewpoint = np.r_[support.position[:2] - wrist_offset, high[2] + .17]
        frame, reached = yield from self.move(frame, viewpoint, -1., yaw=yaw, tolerance=.014)
        if reached and frame.aperture > .025:
            positions = []
            for _ in range(2):
                search = frame.searches.get(CAMERAS[1])
                if search:
                    hits = self.camera_matches(frame, source.label, high)
                    hits = [hit for hit in hits if np.linalg.norm(hit.position[:2] - high[:2]) < .026]
                    for hit in hits:
                        point = self.confirm_wrist(frame, hit, measure_height=True)
                        if point is None:
                            continue
                        height = point.position[2] - support.position[2]
                        if (.010 <= height <= source.span[2] + .011
                                and np.linalg.norm(point.position[:2] - support.position[:2]) <= .031):
                            positions.append(point.position)
                            break
                frame = yield from self.hold(frame, -1., 4)
            if len(positions) == 2 and np.linalg.norm(positions[0] - positions[1]) < .018:
                self.log("stack_checked", stable=True)
                return frame, True
        self.log("stack_checked", stable=False)
        return frame, False

    def slide(self, frame, skill, source, target):
        direction = np.asarray(DIRECTIONS.get(skill.direction, DIRECTIONS["front"]))
        requested = source.position[:2] + direction * skill.distance
        if target is not None:
            clearance = target.span[0] / 2 + (.109 if target.label == "stove" else .065)
            requested = target.position[:2] + direction * clearance
        displacement = requested - source.position[:2]
        distance = np.linalg.norm(displacement)
        if distance < .02 or distance > .38:
            return frame, False
        vector = displacement / distance
        if skill.operation == "push":
            return (yield from self.push(frame, skill, source, requested))
        frame, picked = yield from self.pickup(frame, skill.source, source,
                                               source.position[2] + .1, slide=True)
        if picked is None:
            return frame, False
        source, offset, height, yaw = picked
        end = (source.position[:2] + displacement if target is None else requested) + offset - vector * .007
        path = end - frame.position[:2]
        travel = np.linalg.norm(path)
        if travel > .007:
            frame = yield from self.drive(frame, path / travel, travel, height, 1., downward(yaw), .005, .043)
        frame = yield from self.hold(frame, -1., 9)
        clear = frame.position + np.r_[np.asarray([-vector[1], vector[0]]) * .063, .16]
        frame, _ = yield from self.move(frame, clear, -1., yaw=yaw)
        expected = np.r_[end - offset, source.position[2]]
        detections = self.camera_matches(frame, source.label, expected)
        moved = min((np.linalg.norm(hit.position[:2] - expected[:2]) for hit in detections), default=1.)
        if moved >= .034:
            predicted = Detection(source.label, expected, self.library.cameras[self.profile].project(expected),
                                  source.span, .17)
            frame, verified = yield from self.inspect(frame, skill.source, predicted, -1.)
            if verified is not None:
                moved = float(np.linalg.norm(verified.position[:2] - expected[:2]))
        self.log("slide_checked", label=source.label, error=float(moved))
        return frame, moved < .042

    def push(self, frame, skill, candidate, destination):
        frame, confirmed = yield from self.inspect(frame, skill.source, candidate, -1.)
        if confirmed is None:
            return frame, False
        previous = confirmed
        height = self.surface + max(.009, min(.05, .53 * confirmed.span[2]))
        for attempt in range(1 + self.max_retries):
            remaining = destination - confirmed.position[:2]
            distance = np.linalg.norm(remaining)
            if distance <= .024:
                return frame, True
            direction = remaining / distance
            across = np.array([-direction[1], direction[0]])
            radius = float(np.linalg.norm(confirmed.span[:2] * direction) / 2)
            yaw = (-np.pi / 2, np.pi / 2, -np.pi / 2)[attempt] if confirmed.label == "plate" else 0.
            tilt = (.27, .38, .42)[attempt] if confirmed.label == "plate" else 0.
            axis = np.cross([0., 0., 1.], np.r_[direction, 0.])
            orientation = quaternion_product(np.r_[axis * np.sin(tilt / 2), np.cos(tilt / 2)], downward(yaw))
            offset = -direction * (radius + .001) + across * (0., .018, -.016)[attempt]
            approach = np.r_[confirmed.position[:2] + offset - direction * .010, self.surface + .265]
            frame = yield from self.hold(frame, 1., 9)
            frame, reached = yield from self.move(frame, approach, 1., orientation=orientation,
                                                   tolerance=.008, limit=55, rotation_tolerance=.125)
            if not reached:
                reached = (np.linalg.norm(frame.position - approach) < .028
                           and np.linalg.norm(rotation_error(orientation, frame.quaternion)) < .2)
            if reached:
                frame, reached = yield from self.move(frame, np.r_[approach[:2], height + .004], 1.,
                                                       tolerance=.009, speed=.85, limit=53,
                                                       orientation=orientation, rotation_tolerance=.125)
                if not reached:
                    reached = (abs(frame.position[2] - height) < .027
                               and np.linalg.norm(frame.position[:2] - approach[:2]) < .024)
            if not reached:
                continue
            self.attempts += 1
            travel = min(.32, distance + .028)
            frame = yield from self.drive(frame, direction, travel, height + .002, 1., orientation,
                                          .010, .055, contact_tolerance=(.017, .022))
            signed_travel = (frame.position[:2] - approach[:2]) @ direction
            expected = confirmed.position.copy()
            expected[:2] += direction * max(0., signed_travel - .025)
            frame, _ = yield from self.move(frame, frame.position + [0., 0., .19], -1., tolerance=.015)
            hits = self.camera_matches(frame, confirmed.label)
            candidates = [hit for hit in hits
                          if np.linalg.norm(hit.position[:2] - expected[:2]) < .11
                          and (hit.position[:2] - previous.position[:2]) @ direction > -.022]
            if not candidates:
                frame, confirmed = yield from self.inspect(frame, skill.source, confirmed, -1.)
                if confirmed is None:
                    break
                continue
            confirmed = min(candidates, key=lambda hit: hit.cost + .7 * np.linalg.norm(hit.position - expected))
            error = float(np.linalg.norm(confirmed.position[:2] - destination))
            self.log("push_checked", attempt=attempt + 1, point=confirmed.position.tolist(), error=error)
            if error <= .027:
                return frame, True
            if attempt >= self.max_retries:
                break
            frame, confirmed = yield from self.inspect(frame, skill.source, confirmed, -1.)
            if confirmed is None:
                break
            previous = confirmed
        return frame, False

    def engage_drawer(self, frame, point, direction, orientation):
        stable = 0
        for elapsed in range(1, 20):
            error = point - frame.position
            angle = rotation_error(orientation, frame.quaternion)
            next_frame = yield self.action(error, angle, 1., speed=.43)
            stable = stable + 1 if abs(next_frame.aperture - frame.aperture) < .001 else 0
            frame = next_frame
            if (elapsed >= 9 and stable >= 3 and .022 < frame.aperture < .077
                    and np.linalg.norm(point - frame.position) < .018
                    and np.linalg.norm(frame.velocity) < .0025):
                break
        self.log("drawer_engaged", aperture=frame.aperture,
                 clearance=float((frame.position[:2] - point[:2]) @ direction), steps=elapsed)
        return frame

    def drawer_handle(self, frame, skill, cabinet):
        label = DRAWERS.get(skill.source.location)
        if cabinet is None or cabinet.axis is None or not label:
            return None, None
        if cabinet.label == "white_cabinet":
            label = f"white_{label}"
        geometry = self.library.known_geometry(label, self.profile)
        if not geometry:
            return None, None
        direction = cabinet.axis
        height, span = geometry
        face = abs(direction) @ cabinet.span[:2] / 2 + .008
        start = np.r_[cabinet.position[:2] + direction * face, height]
        interval = (-.027, .053) if skill.operation == "open" else (.045, .18)
        expected = start + np.r_[direction * (0. if skill.operation == "open" else .128), 0.]
        rail = (start, direction, interval)
        matches = self.camera_matches(frame, label, expected, rail)
        if matches:
            best = min(matches, key=lambda item: item.cost + .7 * np.linalg.norm(item.position - expected))
            if np.linalg.norm(best.position - expected) < .043:
                return best, start
        camera = self.library.cameras[self.profile]
        return Detection(label, expected, camera.project(expected), span, .17), start

    def drawer(self, frame, skill, handle, cabinet, start):
        direction = cabinet.axis
        yaw = (np.arctan2(direction[1], direction[0]) + np.pi) % np.pi - np.pi / 2
        opening = skill.operation == "open"
        white = cabinet.label == "white_cabinet"
        original = None
        for attempt in range(1 + self.max_retries):
            scans = SCAN_OFFSETS
            if opening and not attempt and handle.label.endswith("drawer_bottom"):
                scans = (tuple(.038 * direction), *SCAN_OFFSETS[:2])
            frame, confirmed = yield from self.inspect(frame, skill.source, handle, -1., view_offsets=scans)
            if confirmed is None:
                return frame, False
            if original is None:
                original = confirmed.position
            low = handle.label.endswith("drawer_bottom") and confirmed.position[2] - self.surface < .078
            side_close = not opening and attempt > 0
            tilted_entry = low or (white and opening) or side_close
            height = (.006, .008, .003)[attempt]
            tilt_degrees = (79., 85., 73.)[attempt]
            roll = 0.
            lateral = (0., .018, -.018)[attempt]
            if low and opening:
                # Keep one finger alongside the low handle while clearing the tabletop.
                tilt_degrees, roll, lateral, height = ((126., 90., 0., .006),
                                                       (138., 68., .020, .009),
                                                       (134., 70., -.020, .007))[attempt]
            elif white and opening:
                tilt_degrees, roll, lateral, height = ((110., 55., .015, .012),
                                                       (122., 60., .010, .010),
                                                       (130., 90., .018, .008))[attempt]
            elif low or side_close:
                tilt_degrees = (126., 130., 134.)[attempt]
                roll = 90.
            point = confirmed.position + [0., 0., height]
            stand_off = (.133 if opening else .105) if tilted_entry else (.119 if opening else .063)
            outside = point + np.r_[direction * stand_off, 0.]
            above_height = outside[2] + .158 if tilted_entry else max(outside[2] + .147, self.surface + .33)
            above = np.r_[outside[:2], above_height]
            grip = -1. if opening else 1.
            frame, reached = yield from self.move(frame, above, grip, yaw=yaw, tolerance=.009,
                                                   fast=low and opening)
            if reached and grip > 0:
                frame = yield from self.hold(frame, grip, 10)
            orientation = None
            if opening or tilted_entry:
                tangent = np.cross(np.r_[direction, 0.], [0., 0., 1.])
                azimuth = np.arctan2(direction[1], direction[0]) - np.pi / 2
                tilt = np.deg2rad(tilt_degrees) / 2
                if tilted_entry:
                    azimuth += np.copysign(np.deg2rad(roll), direction[1])
                orientation = quaternion_product(np.r_[tangent * np.sin(tilt), np.cos(tilt)],
                                                 np.array([0., 0., np.sin(azimuth / 2), np.cos(azimuth / 2)]))
            if reached and tilted_entry:
                frame, reached = yield from self.move(frame, above, grip, orientation=orientation,
                                                       tolerance=.013, limit=45, rotation_tolerance=.11)
            if reached:
                frame, reached = yield from self.move(frame, outside, grip, yaw=yaw,
                                                       tolerance=.009 if tilted_entry else .005,
                                                       speed=.64 if tilted_entry else .61, contact=True,
                                                       orientation=orientation, limit=60 if tilted_entry else 50,
                                                       rotation_tolerance=.13 if tilted_entry else .075)
                if not reached and orientation is not None:
                    heading = np.linalg.norm(rotation_error(orientation, frame.quaternion))
                    reached = (np.linalg.norm(frame.position - outside) < (.029 if tilted_entry else .022)
                               and heading < (.22 if tilted_entry else .13))
                    if tilted_entry and not opening and not reached:
                        # The closed jaws may descend as they advance from the front of the handle.
                        delta = frame.position - outside
                        reached = (np.linalg.norm(delta[:2]) < .036 and 0. < delta[2] < .108 and heading < .23
                                   and (frame.position[:2] - point[:2]) @ direction > .055)
            if reached and opening:
                across = np.array([-direction[1], direction[0]])
                inset = (.015, .013, .01)[attempt] if tilted_entry else (.016, .013, .013)[attempt]
                approach = point + np.r_[-direction * inset + across * lateral, 0.]
                frame, reached = yield from self.move(frame, approach, -1., yaw=yaw,
                                                       tolerance=.009 if tilted_entry else .007,
                                                       speed=.54 if tilted_entry else .48, contact=True,
                                                       orientation=orientation,
                                                       rotation_tolerance=.13 if tilted_entry else .10)
                delta = frame.position - point
                reached |= (abs(delta[:2] @ direction) < .042
                            and abs(delta[:2] @ across) < .027 and abs(delta[2]) < .027
                            and np.linalg.norm(rotation_error(orientation, frame.quaternion))
                            < (.23 if tilted_entry else .15))
            if not reached:
                if orientation is not None:
                    frame, _ = yield from self.move(frame, outside + [0., 0., .10], -1.,
                                                     orientation=orientation, tolerance=.018, limit=32)
                    frame, _ = yield from self.move(frame, above, -1., yaw=0., tolerance=.016, limit=43)
                continue
            self.attempts += 1
            if opening:
                frame = yield from self.engage_drawer(frame, approach, direction, orientation)
            anchor = frame.position.copy()
            if opening:
                displacement = .185 if tilted_entry else .18
            else:
                displacement = (start[:2] - anchor[:2]) @ direction - (.041 if low else .027)
            min_aperture = .006 if tilted_entry and opening else 0.
            if not opening or frame.aperture > max(.0032, min_aperture):
                push_height = point[2] if tilted_entry and not opening else anchor[2]
                frame = yield from self.drive(frame, direction * np.sign(displacement), abs(displacement),
                                              push_height, 1., downward(yaw) if orientation is None else orientation,
                                              .008 if tilted_entry else .006, .046 if tilted_entry else .048,
                                              min_aperture=min_aperture)
            self.log("drawer_motion", operation=skill.operation, aperture=frame.aperture,
                     point=frame.position.tolist())
            slipped = bool(min_aperture and frame.aperture < min_aperture)
            motion_supported = opening or (confirmed.position[:2] - frame.position[:2]) @ direction > .012
            frame = yield from self.hold(frame, -1., 10)
            if slipped:
                self.log("drawer_slipped")
                clear = frame.position + np.r_[direction * .065, 0.]
                frame, _ = yield from self.move(frame, clear, -1., orientation=orientation,
                                                 tolerance=.016, limit=27)
            retreat = frame.position + np.r_[direction * (.075 if tilted_entry else .04), .145]
            if orientation is not None:
                frame, _ = yield from self.move(frame, retreat, -1., orientation=orientation, tolerance=.016)
            frame, _ = yield from self.move(frame, retreat, -1., yaw=0., tolerance=.015, limit=58)
            expected = start + np.r_[direction * (.128 if opening else 0.), 0.]
            after = self.camera_matches(frame, handle.label, expected, (start, direction, (-.03, .18)))
            if after:
                best = min(after, key=lambda hit: hit.cost + .75 * np.linalg.norm(hit.position - expected))
                motion_direction = direction if opening else -direction
                travel = float((best.position[:2] - original[:2]) @ motion_direction)
                self.log("drawer_checked", travel=travel)
                longitudinal = abs((best.position[:2] - expected[:2]) @ direction)
                if motion_supported and travel > (.14 if slipped else .11) and longitudinal < .023:
                    return frame, True
                gained = (best.position[:2] - confirmed.position[:2]) @ motion_direction
                if motion_supported and np.linalg.norm(best.position - start) < .16 and (not slipped or gained > .02):
                    handle = best
        return frame, False

    def run(self):
        frame = yield
        if not all(camera in frame.views for camera in CAMERAS):
            for _ in range(self.max_scans):
                frame = yield self.idle()
                if all(camera in frame.views for camera in CAMERAS):
                    break
            else:
                self.failed = "missing_jpeg_views"
                return
        self.profile = self.library.profile(frame.position)
        if self.profile is None:
            self.failed = "unknown_camera_profile"
            return
        self.surface = self.library.surfaces[self.profile]
        if prohibits_motion(self.instruction):
            self.failed = "unsupported_instruction"
            return
        plan = parse_instruction(self.instruction) or self.model.plan(self.instruction, frame.raw)
        if not plan:
            self.failed = "unsupported_instruction"
            return
        self.log("plan", skills=[skill.operation for skill in plan])
        placed = {}
        for plan_index, skill in enumerate(plan):
            previous = placed.get(skill.target, [])
            is_drawer = skill.operation in ("open", "close")
            same_kind_stack = (skill.operation == "stack" and skill.target is not None
                               and skill.source.kind == skill.target.kind
                               and not (skill.source.between or skill.target.between
                                        or skill.source.near or skill.target.near))
            if is_drawer:
                cabinets = self.camera_matches(frame, "cabinet") + self.camera_matches(frame, "white_cabinet")
                cabinet = min(cabinets, key=lambda hit: hit.cost, default=None)
                source, start = self.drawer_handle(frame, skill, cabinet)
                if source is None:
                    source = self.model_detect(frame, skill.source)
                if source is not None:
                    self.log("target", label=source.label, point=source.position.tolist(),
                             score=round(source.cost, 3))
            elif same_kind_stack:
                source, target = self.stack_pair(frame, skill, previous)
                source = source or self.model_detect(frame, skill.source)
                target = target or self.model_detect(frame, skill.target)
            else:
                choose_any = not (skill.source.location or skill.source.between or skill.source.near) and sum(
                    item.source == skill.source for item in plan) > 1
                source = self.observe(frame, skill.source, previous, choose_any)
            if not same_kind_stack:
                target = self.observe(frame, skill.target)
            if (source is not None and target is not None and source.label == target.label
                    and np.linalg.norm(source.position[:2] - target.position[:2]) < .047):
                target = None if same_kind_stack else self.observe(frame, skill.target, (source.position,))
            if not is_drawer and (source is None or (skill.target and target is None)):
                origin = frame.position.copy()
                for dx, dy in SCAN_OFFSETS[1:1 + self.max_scans]:
                    viewpoint = np.r_[origin[:2] + [dx, dy], max(origin[2], self.surface + .24)]
                    frame, _ = yield from self.move(frame, viewpoint, self.gripper, tolerance=.012, limit=35)
                    if same_kind_stack:
                        source, target = self.stack_pair(frame, skill, previous)
                    else:
                        if source is None:
                            source = self.observe(frame, skill.source, previous, choose_any)
                        if target is None:
                            target = self.observe(frame, skill.target)
                    if source is not None and (skill.target is None or target is not None):
                        break
            if source is None or (skill.target and target is None):
                self.failed = "target_not_localized"
                return
            if is_drawer:
                if cabinet is None or start is None:
                    self.failed = "drawer_rail_unconfirmed"
                    return
                frame, ok = yield from self.drawer(frame, skill, source, cabinet, start)
            elif skill.operation in ("push", "pull"):
                frame, ok = yield from self.slide(frame, skill, source, target)
            else:
                total = sum(item.target == skill.target for item in plan)
                offset = np.zeros(2)
                if total > 1 and target.label in ("basket", "tray"):
                    radius = np.minimum(target.span[:2] * .18, [.031, .027])
                    slot = ((-1, -1), (1, 1), (1, -1), (-1, 1), (0, 0))[len(previous)]
                    offset = radius * np.asarray(slot)
                frame, ok = yield from self.place(frame, skill, source, target, offset,
                                                 more=plan_index < len(plan) - 1)
                if ok:
                    placed.setdefault(skill.target, []).append(target.position + np.r_[offset, 0.])
            if not ok:
                self.failed = f"{skill.operation}_unconfirmed"
                return
            self.completed += 1
