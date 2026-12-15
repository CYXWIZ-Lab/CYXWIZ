# Made with Make a Python node in CyxWiz.
# The decorator and the settings follow the form; the method bodies are yours.
import pycyxwiz as cyx
from pycyxwiz import nodes


@nodes.reward_term(
    id="project.catdog.target_height",
    name="TargetHeight",
    version="1.0.0",
    display_name="Target height",
    description="1 at the target height, less the further the body is from it",
)
class TargetHeight:
    body = nodes.Quantity(size=3, description="Position of the body whose height counts")
    target = nodes.Param(float, default=1.25, min=0.0, description="Target height (m)")

    def value(self, step):
        height = step[self.body].slice(1, 2, 3)  # the z column, one row per copy
        return 1.0 - (height - self.target).abs()  # one number per copy
