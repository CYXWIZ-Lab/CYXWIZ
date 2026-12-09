kind: changed
area: training
page: usage/rl_training.md

The PPO stability gate has a judge, `cyxwiz-engine/tests/judge_rl_stability_gate.py`, and a new rule for the tasks that stop at their target return (CartPole-v1, InvertedPendulum-v5 on ten seeds): a group passes when its share of seeds reaching the target is not below Stable-Baselines3's and the median step at which they reach it lies inside SB3's range. A single seed outside SB3's range is reported, no longer failing: at ten seeds which seed is slow is chance, and the earlier rule (every seed inside the range) failed builds that learn alike. HalfCheetah-v5 keeps its final-return rule. A run that failed or was stopped, or ran a smaller step budget than SB3's, fails its group instead of being judged by its partial result.
