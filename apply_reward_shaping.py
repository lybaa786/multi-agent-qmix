"""Adds lightweight reward shaping to EPyMARL (SMAC + SMACv2).

Run from inside the epymarl folder:  python apply_reward_shaping.py
It creates src/envs/reward_shaping.py and adds a few lines to the two SMAC
wrappers and the two env config files. Run `git diff` afterwards to see them.
"""
import sys
from pathlib import Path

SHAPER_CODE = '"""Lightweight potential-based reward shaping for SMAC and SMACv2.\n\nIdea (Ng et al., 1999): add a small extra reward each step\n\n    F = gamma * Phi(next state) - Phi(state)\n\nwhere Phi is a "potential" that says how good a state looks.\nHere Phi = beta * (my team\'s health share - enemy team\'s health share).\n\n- Health share = (health + shield) left / (max health + max shield), between 0 and 1.\n- At the start both teams are full, so Phi = 0.\n- When the episode ends, Phi(next state) is set to 0, so the best strategy\n  stays the same as without shaping (this is what "potential-based" guarantees).\n- beta = 0 turns shaping off, so the code gives exactly the normal reward.\n"""\n\n\ndef _health_share(units):\n    """Fraction of total health + shield still left for a dict of units."""\n    left, full = 0.0, 0.0\n    for unit in units.values():\n        if unit.health > 0:  # a dead unit counts as 0 (ignore leftover shield)\n            left += unit.health + unit.shield\n        full += unit.health_max + unit.shield_max\n    return left / full if full > 0 else 0.0\n\n\nclass PotentialShaper:\n    def __init__(self, beta=0.0, gamma=0.99):\n        self.beta = float(beta)\n        self.gamma = float(gamma)\n        self.last_phi = 0.0\n\n    def potential(self, sc2_env):\n        """Phi(state) = beta * (ally health share - enemy health share)."""\n        ally = _health_share(sc2_env.agents)\n        enemy = _health_share(sc2_env.enemies)\n        return self.beta * (ally - enemy)\n\n    def reset(self, sc2_env):\n        """Call after env.reset(): remember Phi of the first state."""\n        self.last_phi = self.potential(sc2_env) if self.beta != 0 else 0.0\n\n    def shape(self, sc2_env, reward, terminated):\n        """Return the normal reward plus the shaping bonus F."""\n        if self.beta == 0:\n            return reward\n        next_phi = 0.0 if terminated else self.potential(sc2_env)\n        bonus = self.gamma * next_phi - self.last_phi\n        self.last_phi = next_phi\n        return reward + bonus\n'


def insert_after(path, anchor, new_lines):
    """Insert new_lines right after the first line containing anchor."""
    p = Path(path)
    text = p.read_text()
    if anchor not in text:
        sys.exit(f"ERROR: could not find {anchor!r} in {path}. Send this error to Claude.")
    start = text.index(anchor)
    end = text.index("\n", start) + 1
    p.write_text(text[:end] + new_lines + text[end:])


def edit_wrapper(path):
    text = Path(path).read_text()
    if "PotentialShaper" in text:
        print(f"{path}: already has reward shaping, skipping")
        return
    insert_after(path, "from .multiagentenv import MultiAgentEnv",
                 "from .reward_shaping import PotentialShaper\n")
    insert_after(path, "def __init__(self, map_name, seed, **kwargs):",
                 "        # reward shaping settings (beta=0 means off); removed before SMAC sees them\n"
                 "        self.shaper = PotentialShaper(\n"
                 "            beta=kwargs.pop(\"shaping_beta\", 0.0),\n"
                 "            gamma=kwargs.pop(\"shaping_gamma\", 0.99),\n"
                 "        )\n")
    insert_after(path, "rews, terminated, info = self.env.step(actions)",
                 "        rews = self.shaper.shape(self.env, rews, terminated)\n")
    insert_after(path, "obss, _ = self.env.reset()",
                 "        self.shaper.reset(self.env)\n")
    print(f"{path}: added reward shaping")


def edit_config(path):
    text = Path(path).read_text()
    if "shaping_beta" in text:
        print(f"{path}: already has shaping_beta, skipping")
        return
    insert_after(path, "env_args:",
                 "  shaping_beta: 0.0 # reward shaping strength, 0 = off\n"
                 "  shaping_gamma: 0.99 # should match gamma in default.yaml\n")
    print(f"{path}: added shaping_beta: 0.0")


if not Path("src/envs/smac_wrapper.py").exists():
    sys.exit("ERROR: run this from inside the epymarl folder (cd ~/lyba/epymarl)")
Path("src/envs/reward_shaping.py").write_text(SHAPER_CODE)
print("src/envs/reward_shaping.py: created")
edit_wrapper("src/envs/smac_wrapper.py")
edit_wrapper("src/envs/smacv2_wrapper.py")
edit_config("src/config/envs/sc2.yaml")
edit_config("src/config/envs/sc2v2.yaml")
print("Done. Check the changes with: git diff")
