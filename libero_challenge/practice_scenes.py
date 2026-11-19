"""Windows-side public practice cases; none of this is part of the agent ZIP."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    name: str
    suite: str
    task: int
    initial: int
    seed: int
    budget: int
    reference: int
    instruction: str = ""
    targets: int = 1
    measure_pull: bool = False


PUBLIC = (
    Case("black-bowl", "libero_spatial", 2, 0, 42, 600, 300),
    Case("alphabet-soup", "libero_object", 0, 1, 43, 600, 300),
    Case("soup-and-sauce", "libero_10", 0, 2, 44, 1000, 600, targets=2),
)

GENERALIZATION = (
    Case("paraphrase", "libero_spatial", 2, 46, 153, 600, 300,
         "Set the dark bowl in the centre onto the dish."),
    Case("bowl-between", "libero_spatial", 0, 46, 153, 600, 300),
    Case("soup-in-tray", "libero_90", 55, 46, 153, 600, 300),
    Case("stack-bowls", "libero_90", 16, 46, 153, 700, 350),
    Case("push-plate", "libero_goal", 5, 46, 153, 700, 350),
    Case("open-drawer", "libero_goal", 0, 46, 153, 700, 350),
    Case("close-drawer", "libero_90", 0, 46, 153, 700, 350),
    Case("pull-soup", "libero_object", 0, 46, 153, 600, 300,
         "Pull the alphabet soup can 6 cm toward the front.", measure_pull=True),
)

ROBUSTNESS = (
    Case("bowl-next-to-plate", "libero_spatial", 8, 12, 401, 600, 300),
    Case("stack-middle-on-back", "libero_90", 17, 12, 401, 700, 350),
    Case("living-room-soup", "libero_90", 50, 12, 401, 600, 300),
    Case("wood-open-bottom", "libero_90", 6, 12, 401, 700, 350),
    Case("wood-open-top", "libero_90", 7, 12, 401, 700, 350),
    Case("kitchen2-open-top", "libero_90", 11, 12, 401, 700, 350),
    Case("white-close-bottom", "libero_90", 22, 12, 401, 700, 350),
    Case("white-close-then-open", "libero_90", 23, 12, 401, 1000, 500, targets=2),
)

LANGUAGE = (
    Case("bowl-nearest-english", "libero_spatial", 8, 24, 673, 600, 300,
         "Set the black bowl nearest to the plate onto the dish."),
    Case("bowl-beside-chinese", "libero_spatial", 8, 24, 673, 600, 300,
         "把盘子旁边的黑碗放到盘子上。"),
    Case("bowl-between-chinese", "libero_spatial", 0, 24, 673, 600, 300,
         "把盘子和小烤碗之间的黑碗放在盘子上。"),
    Case("drawer-after-english", "libero_90", 23, 24, 673, 1000, 500,
         "After shutting the bottom drawer, pull the top drawer open.", targets=2),
    Case("drawer-then-chinese", "libero_90", 23, 24, 673, 1000, 500,
         "先关闭底层抽屉，再打开顶层抽屉。", targets=2),
)

GROUPS = {"public": PUBLIC, "generalization": GENERALIZATION, "robustness": ROBUSTNESS,
          "language": LANGUAGE}
