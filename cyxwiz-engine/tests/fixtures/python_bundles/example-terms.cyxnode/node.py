"""Task terms for the tests: good ones, and one of each mistake."""
import pycyxwiz as cyx
from pycyxwiz import nodes

ID = "com.example.terms"


@nodes.reward_term(ID, "Upright", "1.0.0", description="1 when the pole is upright, less the further it leans")
class Upright:
    angle = nodes.Quantity(size=1, description="The pole's angle")
    scale = nodes.Param(float, default=1.0, min=0.0, description="How much a radian costs")

    def value(self, step):
        return 1.0 - step[self.angle].abs() * self.scale


@nodes.reward_term(ID, "Calm", "1.0.0", display_name="Calm cart",
                   description="Less the faster the cart goes; a fall costs 5")
class Calm:
    """Reads the observation, the action and the ends, no quantity"""

    def value(self, step):
        speed = step.observation.slice(1, 1, 2).reshape([step.copies])
        pushed = step.action.reshape([step.copies]) * 0.25
        return pushed - speed * speed * step.seconds - step.terminated * 5.0


@nodes.reward_term(ID, "Wide", "1.0.0", description="Wrong: four numbers per copy")
class Wide:
    def value(self, step):
        return step.observation


@nodes.reward_term(ID, "Remembers", "1.0.0", description="Wrong: another answer every time")
class Remembers:
    calls = 0

    def value(self, step):
        self.calls += 1
        return step.terminated + float(self.calls)


@nodes.reward_term(ID, "Infinite", "1.0.0", description="Wrong: divides by zero without an error")
class Infinite:
    def value(self, step):
        return 1.0 / (step.terminated * 0.0)


@nodes.reward_term(ID, "Fails", "1.0.0", description="Wrong: raises an error")
class Fails:
    def value(self, step):
        return step.terminated * (1 / 0)


@nodes.observation_term(ID, "Lean", "1.0.0", size=2, description="The pole's angle in degrees, and the action the cart took")
class Lean:
    angle = nodes.Quantity(size=1, description="The pole's angle")

    def observe(self, step):
        return cyx.Tensor.cat([step[self.angle] * 57.29578, step.action], 1)


@nodes.ending_term(ID, "Leaning", "1.0.0", description="Ends the episode when the pole leans further than a limit")
class Leaning:
    angle = nodes.Quantity(size=1, description="The pole's angle")
    limit = nodes.Param(float, default=0.1, min=0.0, description="The furthest it may lean (rad)")

    def ended(self, step):
        return step[self.angle].abs() > self.limit


@nodes.ending_term(ID, "Half", "1.0.0", description="Wrong: neither 0 nor 1")
class Half:
    def ended(self, step):
        return step.terminated + 0.5
