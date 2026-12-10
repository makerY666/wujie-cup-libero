"""Unit tests for instruction parsing and validated skill schemas."""

import unittest

from libero_challenge.instructions import parse_instruction, prohibits_motion
from libero_challenge.model_fallback import model_plan, model_regions


class InstructionTests(unittest.TestCase):
    def test_public_tasks(self):
        bowl = parse_instruction("pick up the black bowl from table center and place it on the plate")
        self.assertEqual([(s.operation, s.source.kind, s.target.kind) for s in bowl],
                         [("place_on", "bowl", "plate")])
        soup = parse_instruction("pick up the alphabet soup and place it in the basket")
        self.assertEqual([(s.operation, s.source.kind, s.target.kind) for s in soup],
                         [("place_in", "soup", "basket")])
        both = parse_instruction("put both the alphabet soup and the tomato sauce in the basket")
        self.assertEqual([s.source.kind for s in both], ["soup", "sauce"])
        self.assertTrue(all(s.operation == "place_in" and s.target.kind == "basket" for s in both))

    def test_spatial_references(self):
        beside = parse_instruction("把盘子旁边的黑碗放到盘子上。")[0]
        self.assertEqual((beside.source.kind, beside.source.near), ("bowl", "plate"))
        between = parse_instruction("把盘子和小烤碗之间的黑碗放在盘子上。")[0]
        self.assertEqual(between.source.between, ("plate", "ramekin"))

    def test_sequential_drawer_commands(self):
        english = parse_instruction("After shutting the bottom drawer, pull the top drawer open.")
        chinese = parse_instruction("先关闭底层抽屉，再打开顶层抽屉。")
        for plan in (english, chinese):
            self.assertEqual([s.operation for s in plan], ["close", "open"])
            self.assertEqual([s.source.location for s in plan], ["bottom", "top"])

    def test_prohibition_and_unknown_instruction(self):
        self.assertTrue(prohibits_motion("Do not move the black bowl."))
        self.assertEqual(parse_instruction("Do not move the black bowl."), [])
        self.assertEqual(parse_instruction("sing a song"), [])


class ModelSchemaTests(unittest.TestCase):
    def test_valid_plan(self):
        plan = model_plan({"skills": [{
            "operation": "place_in",
            "source": {"kind": "soup"},
            "target": {"kind": "basket"},
        }]})
        self.assertEqual(len(plan), 1)
        self.assertEqual(plan[0].distance, .06)

    def test_invalid_plans(self):
        invalid = [
            {},
            {"skills": []},
            {"skills": [{"operation": "dance", "source": {"kind": "soup"}}]},
            {"skills": [{"operation": "place_in", "source": {"kind": "soup"}}]},
            {"skills": [{"operation": "push", "source": {"kind": "soup"}, "distance_cm": 1}]},
            {"skills": [{"operation": "open", "source": {"kind": "soup"}}]},
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                model_plan(value)

    def test_regions(self):
        self.assertEqual(model_regions({"agentview": [1, 2, 20, 30], "robot0_eye_in_hand": None}),
                         {"agentview": (1.0, 2.0, 20.0, 30.0)})
        for value in ({"agentview": [0, 0, 1, 1]}, {"agentview": [0, 0, 128, 128]},
                      {"front": [0, 0, 10, 10]}, {"agentview": [0, 0, "10", 20]}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                model_regions(value)


if __name__ == "__main__":
    unittest.main()
