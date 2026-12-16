# SPDX-License-Identifier: Apache-2.0
# Part of the CyxWiz plugin SDK examples (see cmake/sdk/NOTICE).
"""Three reward terms for a robot that should stand or walk.

    python locomotion_rewards.py    writes nodes/locomotion-rewards.cyxnode beside this file

How they work: docs/sdk/guides/reward-terms.md.
"""
from pycyxwiz import nodes

ID = "cyxwiz.examples.locomotion_rewards"


@nodes.reward_term(ID, "TargetHeight", "1.0.0", display_name="Target height",
                   description="1 at the target height, less the further the body is from it")
class TargetHeight:
    body = nodes.Quantity(size=3, description="Position of the body whose height counts")
    target = nodes.Param(float, default=1.25, min=0.0, description="Target height (m)")

    def value(self, step):
        height = step[self.body].slice(1, 2, 3)
        return 1.0 - (height - self.target).abs()


@nodes.reward_term(ID, "SpeedMatch", "1.0.0", display_name="Speed match",
                   description="1 at the target speed, falling smoothly to 0 the further the speed is from it")
class SpeedMatch:
    velocity = nodes.Quantity(size=3, description="Linear velocity of the body")
    target = nodes.Param(float, default=1.0, description="Target speed along x (m/s)")
    width = nodes.Param(float, default=0.5, min=0.01, description="How far off still earns a good part (m/s)")

    def value(self, step):
        off = (step[self.velocity].slice(1, 0, 1) - self.target) / self.width
        return (-(off * off)).exp()


@nodes.reward_term(ID, "ActionCost", "1.0.0", display_name="Action cost",
                   description="The mean squared action; give it a negative weight")
class ActionCost:
    def value(self, step):
        return (step.action * step.action).mean(1)


if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    print(nodes.bundle(TargetHeight, SpeedMatch, ActionCost, folder=os.path.join(here, "nodes"),
                       name="locomotion-rewards"))
