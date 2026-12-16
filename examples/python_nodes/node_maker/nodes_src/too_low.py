# Made with Make a Python node in CyxWiz.
# The decorator and the settings follow the form; the method bodies are yours.
import pycyxwiz as cyx
from pycyxwiz import nodes


@nodes.ending_term(
    id="project.catdog.too_low",
    name="TooLow",
    version="1.0.0",
    display_name="Too low",
    description="Ends the episode when the body is lower than a height",
)
class TooLow:
    body = nodes.Quantity(size=3, description="Position of the body whose height counts")
    lowest = nodes.Param(float, default=0.7, min=0.0, description="The episode ends below this height (m)")

    def ended(self, step):
        height = step[self.body].slice(1, 2, 3)  # the z column, one row per copy
        return height < self.lowest  # 1 for a copy that ends, 0 for one that goes on
