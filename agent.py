"""Competition entry point: only public observations cross this interface."""

from libero_challenge.rgb_policy import Manipulation


class Agent:
    def __init__(self):
        self.policy = None

    def configure(self, config):
        self.policy = Manipulation(config)

    def reset(self, goal):
        if self.policy is None:
            self.configure({})
        self.policy.reset(goal)

    def act(self, observation):
        if self.policy is None:
            self.reset({})
        return self.policy.act(observation)
