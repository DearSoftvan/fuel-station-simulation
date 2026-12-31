"""Full-period mixed LCG; midpoint mapping avoids inverse-CDF endpoints."""
class LCG:
    a, c, m = 1664525, 1013904223, 2**32
    def __init__(self, seed=42):
        if not isinstance(seed, int) or not 0 <= seed < self.m:
            raise ValueError('Seed must be an integer in [0, 2**32).')
        self.state = seed
    def random(self):
        self.state = (self.a*self.state + self.c) % self.m
        return (self.state + 0.5)/self.m
