"""LIBERO episode initialization shared by the challenge tools."""

from contextlib import contextmanager

from .smoke import TASKS, configure_libero


@contextmanager
def episodes(task, image_size=256, **kwargs):
    configure_libero()
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    suite_name, task_name = TASKS[task]
    suite = benchmark.get_benchmark(suite_name)()
    task_id = suite.get_task_names().index(task_name)
    states = suite.get_task_init_states(task_id)
    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(task_id),
        camera_heights=image_size,
        camera_widths=image_size,
        hard_reset=False,
        **kwargs,
    )
    try:
        yield env, suite.get_task(task_id).language, states
    finally:
        env.close()


def reset(env, state, seed):
    env.seed(seed)
    env.reset()
    return env.set_init_state(state)
