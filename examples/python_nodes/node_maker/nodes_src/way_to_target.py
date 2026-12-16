# Made with Make a Python node in CyxWiz.
# The decorator and the settings follow the form; the method bodies are yours.
import pycyxwiz as cyx
from pycyxwiz import nodes


@nodes.observation_term(
    id="project.catdog.way_to_target",
    name="WayToTarget",
    version="1.0.0",
    size=3,
    display_name="Way to target",
    description="Where the target is from the body, so a policy can see which way to go",
)
class WayToTarget:
    body = nodes.Quantity(size=3, description="Position of the body that goes there")
    target = nodes.Quantity(size=3, description="Position to go to")

    def observe(self, step):
        return step[self.target] - step[self.body]  # x, y and z, one row per copy
