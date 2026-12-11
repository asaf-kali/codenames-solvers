from manim import DOWN, Scene, Text, Write  # noqa: CPY001, D100  # ty: ignore[import-not-found]
from manimlib import BLUE, RED  # ty: ignore[import-not-found]


class Intro(Scene):  # noqa: D101
    def construct(self):  # noqa: ANN201, D102
        t1 = Text("Code Names Algorithm", color=BLUE)
        t2 = Text("by the Kali brothers", color=RED).scale(0.8).next_to(t1, DOWN)
        self.play(Write(t1))
        self.wait()
        self.play(Write(t2))
        self.wait()
        self.remove(t1, t2)
        self.wait()
