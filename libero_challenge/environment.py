"""LIBERO episode initialization shared by the challenge tools."""

from contextlib import contextmanager

from .smoke import TASKS, configure_libero


@contextmanager
def episodes(task, image_size=256, **kwargs):
    suite_name, task_name = TASKS[task]
    with scene(suite_name, task_name, image_size, **kwargs) as (env, definition, states):
        yield env, definition.language, states


@contextmanager
def scene(suite_name, task, image_size=128, **kwargs):
    configure_libero()
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark(suite_name)(task_order_index=0)
    task_id = task if type(task) is int else suite.get_task_names().index(task)
    states = suite.get_task_init_states(task_id)
    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(task_id),
        camera_heights=image_size,
        camera_widths=image_size,
        hard_reset=False,
        **kwargs,
    )
    try:
        yield env, suite.get_task(task_id), states
    finally:
        env.close()


def reset(env, state, seed):
    env.seed(seed)
    env.reset()
    return env.set_init_state(state)
