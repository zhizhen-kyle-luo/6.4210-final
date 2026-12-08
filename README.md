# Residual RL on a Frozen Diffusion Policy for Peg Insertion under Hole Pose Error

MIT 6.4210 final project by Kyle Luo and Sut Naw. A residual trained with RL on top of a frozen Diffusion Policy inserts a peg in simulation when the hole pose it is given is wrong. With the hole position off by 6 mm, training the residual with that error raises its success from 78 to 98 percent.

- [Report](report.pdf)
- [Video](https://youtu.be/EC8ptsGBcPY?si=RscyjRgDlitntMEx)

## Repository layout

| Path | Contents |
| --- | --- |
| `peg_insertion.py`, `noisy_env.py` | ManiSkill peg insertion task and the hole pose error |
| `diffusion_policy/`, `dp_policy.py` | Diffusion Policy training and the frozen policy used at test time |
| `residual.py`, `ppo.py` | residual and its PPO training |
| `classical.py` | spiral search controller |
| `evaluate.py` | shared evaluation over the hole pose error sweep |
| `start_states/`, `generate_start_states.py` | saved grasped start states for training and held-out evaluation |
| `cluster/`, `scripts/`, `tests/` | cluster job scripts, helper scripts, tests |

Run `uv sync`, then `uv run pytest tests`.

## ManiSkill contributions

Found while building this project:

- [Issue #1525](https://github.com/mani-skill/ManiSkill/issues/1525): the official PegInsertionSide-v1 demonstrations contain duplicate seeds
- [Issue #1528](https://github.com/mani-skill/ManiSkill/issues/1528): demonstrations converted in CPU simulation fail when replayed in GPU simulation
- [Issue #1535](https://github.com/mani-skill/ManiSkill/issues/1535): the motion planning runners drop trajectories when the count is not divisible by the number of processes
- [PR #1536](https://github.com/mani-skill/ManiSkill/pull/1536): fix for #1535, with tests
- [PR #1537](https://github.com/mani-skill/ManiSkill/pull/1537): docs note for #1528
- [PR #1526](https://github.com/mani-skill/ManiSkill/pull/1526): fix for #1525 by another contributor, reviewed by Kyle
