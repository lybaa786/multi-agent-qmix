"""Lightweight potential-based reward shaping for SMAC and SMACv2.

Idea (Ng et al., 1999): add a small extra reward each step

    F = gamma * Phi(next state) - Phi(state)

where Phi is a "potential" that says how good a state looks.
Here Phi = beta * (my team's health share - enemy team's health share).

- Health share = (health + shield) left / (max health + max shield), between 0 and 1.
- At the start both teams are full, so Phi = 0.
- When the episode ends, Phi(next state) is set to 0, so the best strategy
  stays the same as without shaping (this is what "potential-based" guarantees).
- beta = 0 turns shaping off, so the code gives exactly the normal reward.

Positive-only version (positive_only=True):

    F = max(0, Phi(next state) - Phi(state))

- The agents get a bonus when their health lead grows, and 0 when it shrinks,
  so the extra reward is never negative.
- Phi is NOT set to 0 at the end here. Otherwise a team that loses badly
  (Phi below 0) would get a bonus for losing.
- gamma is not used here. Otherwise a team that is behind would get a tiny
  bonus every step for doing nothing.
- This version is no longer potential-based, so the "best strategy stays the
  same" guarantee does not hold.
"""


def _health_share(units):
    """Fraction of total health + shield still left for a dict of units."""
    left, full = 0.0, 0.0
    for unit in units.values():
        if unit.health > 0:  # a dead unit counts as 0 (ignore leftover shield)
            left += unit.health + unit.shield
        full += unit.health_max + unit.shield_max
    return left / full if full > 0 else 0.0


class PotentialShaper:
    def __init__(self, beta=0.0, gamma=0.99, positive_only=False):
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.positive_only = bool(positive_only)
        self.last_phi = 0.0

    def potential(self, sc2_env):
        """Phi(state) = beta * (ally health share - enemy health share)."""
        ally = _health_share(sc2_env.agents)
        enemy = _health_share(sc2_env.enemies)
        return self.beta * (ally - enemy)

    def reset(self, sc2_env):
        """Call after env.reset(): remember Phi of the first state."""
        self.last_phi = self.potential(sc2_env) if self.beta != 0 else 0.0

    def shape(self, sc2_env, reward, terminated):
        """Return the normal reward plus the shaping bonus F."""
        if self.beta == 0:
            return reward
        if self.positive_only:
            next_phi = self.potential(sc2_env)
            bonus = max(0.0, next_phi - self.last_phi)
            self.last_phi = next_phi
            return reward + bonus
        next_phi = 0.0 if terminated else self.potential(sc2_env)
        bonus = self.gamma * next_phi - self.last_phi
        self.last_phi = next_phi
        return reward + bonus
