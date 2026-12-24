# Tetris reinforcement learning laboratory

Train PPO, A2C, or DQN, compare reproducible evaluations, and watch any checkpoint in the Vue client. Existing 227-input/40-action PPO checkpoints still load. Legacy HEURISTIC/PyGAD and NEAT code is retained.

## Quick start

Use Python 3.12 and the pinned dependencies in `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
python -m unittest -v test_training test_rotation_learning test_server test_rl_modular
python train.py --model RL --algorithm ppo --timesteps 1000000 --output-file models/ppo --log-dir logs/ppo --no-plot
python server.py models/ppo_best.zip
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and switch **Current: player** to bot. Set `MODEL=RL` in `.env` for the server; training commands explicitly select RL. `MODE=DEV` enables Flask debug mode. A short run verifies the pipeline; it is not a trained expert.

## Environment and experiment choices

This is a simplified classic-style 10x20 game: seven tetrominoes sampled independently and uniformly, line scores 40/100/300/1200 times level, no hold, wall kicks, combos, or T-spin bonuses. It is **not an exact NES simulator**: the randomizer, rotations, gravity timing, hard drop and 180-degree actions differ. The default agent sees only the current piece; `--preview` exposes one upcoming piece.

| Option | Representation | Tradeoff |
| --- | --- | --- |
| `--observation board` (default) | 200 occupancy cells + 10 normalized heights + 10 normalized per-column hole counts + 7 current-piece indicators | Preserves cavity positions; 227 floats before optional features. |
| `--observation features` | Heights, hole counts, current piece; 27 floats | Smaller MLP input, but different boards can look identical. This is a partially observed approximation. |
| `--preview` | Adds 7 next-piece indicators | Allows anticipatory placements; must be fixed across an algorithm comparison. |
| `--actions placement` (default) | Discrete(40): `rotation * 10 + leftmost occupied column` | One decision per piece; fast credit assignment. Rotates above the chosen column and drops vertically. It excludes slides/tucks and does not check a controller path from spawn. Out-of-range columns clamp; symmetric rotations alias, preserving old checkpoints. |
| `--actions primitive` | Discrete(8): left, right, down, hard drop, clockwise, counterclockwise, 180 degrees, wait | Adds normalized x/y and four rotation indicators to the observation. One gravity tick follows each action unless it already locks; down can descend two rows. Supports movement/rotation during descent, but learning has a longer horizon. |

All observations are in [0, 1]. Primitive decisions use fixed gravity, independent of the player's wall-clock fall speed. Waiting cannot stop gravity. There is no CNN or recurrent model; both observation modes use a 128/128 MLP. A factorized rotation/column action space was avoided because rotation changes which columns fit. A future alternative is a masked set of reachable afterstates; that would require a new checkpoint schema and consistent masking during training, evaluation, and playback.

New training runs use uint8 boards instead of object arrays of color strings. Collision/drop geometry uses cached occupied cells and column heights; an RL placement does not simulate individual falling ticks. The frontend accepts numeric colors. The legacy object representation remains available through `EnvConfig(numeric_board=False)` for API compatibility. The old uneven-height heuristic incorrectly summed heights; it now computes adjacent height differences, so historical heuristic weights may need retuning.

`--max-steps N` imposes an optional decision limit. Time limits return `truncated=True`, while top-out returns `terminated=True`, allowing SB3 to bootstrap correctly. Zero (default) disables the limit. Do not confuse primitive decision counts with placed pieces.

## Rewards

Let `C(board) = .05 * sum(heights) + .5 * holes + .05 * adjacent_height_differences`.

* `--reward survival` (default): each nonterminal lock earns `1 + clip(C_before - C_after, -.5, .5)` plus `2 * cleared_lines`. A terminal decision earns `-5 + 2 * cleared_lines`. Intermediate primitive actions earn zero. Survival earns at least .5 per nonterminal lock, avoiding the previous incentive to die instead of accumulating negative board costs. This explicitly favors survival as well as clearing lines; it is not pure score optimization.
* `--reward lines`: reward equals lines cleared. This is a sparse objective and a useful ablation; early training may produce almost entirely zero rewards.
* `--reward potential`: lines plus `gamma * Phi(next) - Phi(current)`, with `Phi=-C`, and terminal Phi=0. This supplies dense feedback with the discounted potential telescoping property. `--gamma` is shared with the algorithm. Unlike survival shaping, this can give a positive terminal refund or small rewards while gravity advances; those are canceled in the discounted return, not extra survival bonuses. Truncations retain their potential for bootstrapping. Feature observations still hide board detail, so the fully observed policy-invariance argument does not directly apply to that approximation.

Reward totals are only comparable within the same reward/action/gamma configuration. Use held-out **lines and pieces** to compare different rewards. Drop-score bonuses also differ between primitive and placement play, so score alone is a poor cross-mode comparison.

## Algorithms and reproducible runs

Algorithms live in `rl_algorithms.py`; the game configuration is `EnvConfig` in `tetris_game.py`. Training, evaluation, and server playback share the registry and checkpoint metadata. SB3 ZIPs embed the algorithm, schema version, and complete environment configuration. Incompatible resume settings are rejected even if spaces have the same size.

```powershell
python train.py --model RL --algorithm ppo --timesteps 5000000 --seed 0 --output-file models/ppo_s0 --log-dir logs/ppo_s0 --no-plot
python train.py --model RL --algorithm a2c --n-steps 32 --timesteps 5000000 --seed 0 --output-file models/a2c_s0 --log-dir logs/a2c_s0 --no-plot
python train.py --model RL --algorithm dqn --n-envs 1 --learning-rate 0.0001 --timesteps 5000000 --seed 0 --output-file models/dqn_s0 --log-dir logs/dqn_s0 --save-replay-buffer --no-plot
```

* **PPO** is the starting point: clipped updates, gamma .995, GAE .95, four optimizer epochs, KL stopping, entropy coefficient .01. Placement PPO also adds entropy over physically distinct orientations, preventing column-only exploration from satisfying all exploration pressure.
* **A2C** is a simpler on-policy comparison with a single update per rollout and entropy .01. Use shorter rollouts such as `--n-steps 32`; the CLI's shared default is 512. It can be noisier and more sensitive to rollout length and learning rate.
* **DQN** reuses transitions through a 100,000-transition replay buffer, starts updates after 10,000 decisions, uses a target network updated every 2,000 transitions (rounded for vector environments), and epsilon decays from 1 to .05 over the first 30% of the requested training horizon. It performs one gradient update every four vector steps. Increasing `--n-envs` reduces optimizer updates per collected transition, so start with one environment. This is SB3 **vanilla DQN**, not Double/Dueling/Rainbow DQN. `--buffer-size`, `--learning-starts`, and `--batch-size` expose replay tuning.

The global default learning rate is .0003; the DQN example deliberately overrides it. The default is four in-process environments and one PyTorch CPU thread. Small networks often spend more time coordinating threads/processes than computing. Benchmark before using `--vec-env subproc` or more `--torch-threads`. PPO/A2C complete full rollouts, so actual steps can exceed the requested budget. PPO batch size should divide `n_envs * n_steps`.

Repeat comparisons with training seeds 0, 1, and 2. Keep reward, observation, preview, evaluation seeds, and caps identical. Use a fresh `--log-dir` and output name for every experiment. Monitor files get new names if they already exist, but `progress.csv` and `run.json` describe the latest invocation and are replaced; evaluation JSONL is appended.

### Resume and checkpoint behavior

```powershell
python train.py --model RL --model-file models/ppo_s0.zip --timesteps 1000000 --output-file models/ppo_s0_more --log-dir logs/ppo_s0_more --no-plot
python train.py --model RL --model-file models/dqn_s0.zip --replay-buffer models/dqn_s0_replay.pkl --save-replay-buffer --timesteps 1000000 --n-envs 1 --output-file models/dqn_s0_more --log-dir logs/dqn_s0_more --no-plot
```

Resume infers the algorithm and environment, retains model/optimizer state and saved rollout parameters, and defaults to learning rate .0001. PPO uses a tighter .01 KL threshold. Timesteps are additional. Without a DQN replay file, replay starts empty and warmup is renewed. Epsilon schedules follow SB3's resumed training horizon; resume is not bit-for-bit continuation (environment and RNG trajectories restart). The optional replay pickle can be large; load only trusted checkpoints/replay files.

A path that would replace the resume input is renamed with `_finetuned`. The final candidate is always saved separately from `*_best.zip`. Best-model evaluation runs before training, every 100,000 decisions, and at the end on seeds 10000 onward. A candidate is promoted only when neither mean lines nor mean pieces regresses and at least one improves. This conservative rule can reject a lines/survival tradeoff; retain and inspect both best and final checkpoints. The initial untrained/resumed baseline can remain best. DQN replay files belong to the **final** checkpoint, not the best checkpoint.

### Independent evaluation and plots

```powershell
python rl_evaluation.py models/ppo_s0_best.zip --episodes 100 --max-pieces 5000 --seed 20000 --output logs/ppo_s0/heldout.json
python rl_evaluation.py models/ppo_s0_best.zip --random-baseline --episodes 100 --max-pieces 5000 --seed 20000
python plot_training.py logs/ppo_s0 logs/a2c_s0 logs/dqn_s0 --output logs/comparison.png
```

The random baseline uses the supplied checkpoint's environment settings. Without a checkpoint it uses legacy defaults. Evaluation is deterministic, uses an independent environment/RNG, and reports mean/median/std lines, mean pieces, return, score, decisions, and capped episodes. The evaluator caps pieces (and primitive decisions at 20 times that cap); environment time limits also count as capped episodes. A capped result is a lower bound on survival, not a death. Increase the cap when many games reach it. Rotation counts describe placement action choices; primitive mode reports no such histogram. Fixed training-evaluation seeds are a regression screen; use disjoint held-out seeds for comparisons.

## Reading logs and estimating training budget

Each run writes:

* `run.json`: configuration, seed, vectorization, requested budget and main training settings.
* `*.monitor.csv`: episode reward `r`, decision count `l`, score, lines, and pieces, for every environment.
* The console and `progress.csv` report optimizer, rollout and timing metrics every 50,000 total environment timesteps for PPO, A2C and DQN. Set `--log-interval N` to change the timestep interval. Resumed runs use the checkpoint's cumulative counter. Vector workers report on the first step that reaches or crosses each multiple. A run ending between milestones prints a final table.
* `evaluation.jsonl`: evaluation metrics, timestep, placement orientations, and whether the checkpoint was promoted.

Expect noisy, non-monotonic curves. With survival shaping, an agent can raise return by spreading pieces out before it learns line clears. Healthy learning subsequently raises held-out lines and pieces, with training and deterministic evaluation broadly agreeing. Sparse lines reward can remain flat at zero for a long time. Potential-shaping returns have a different scale and terminal refunds, so raw return does not directly measure progress across reward modes.

For PPO, watch KL/clip fraction for excessively large updates and entropy for premature collapse. The custom orientation entropy makes `entropy_loss` more negative than ordinary 40-action entropy; do not compare its absolute value with A2C. Explained variance near one indicates a better value fit, not necessarily good Tetris play. DQN loss may rise as rewards and targets change; epsilon decreasing or TD loss decreasing is not proof of improvement. Never use value loss alone as a stopping rule.

These are **planning budgets, not measured convergence guarantees**:

| Budget (placement decisions) | What to check |
| --- | --- |
| 10k-100k | Validate finite updates, replay warmup, saving/loading, action diversity, and improving survival relative to random play. Some runs may begin clearing occasional lines. |
| 1M-5M | First substantive algorithm/reward comparison. Look for repeatable line-clearing gains across seeds; investigate a flat curve before spending more. |
| 5M-20M | Reasonable next experiment budget for a policy still improving. Evaluate on at least 100 held-out games with a higher cap. |
| Beyond 20M | Continue only with evidence of gains. More steps cannot fix hidden observations, an unsuitable reward, or collapsed exploration. Strong play may require a different representation or algorithm. |

There is no reliable step count at which this stochastic game is "solved." A practical stopping rule is no meaningful held-out improvement over five evaluations spaced 100k-500k steps apart, checked across at least three training seeds; distinguish a poor local plateau from satisfactory performance. Primitive mode has many more decisions per piece and is not covered by the placement budgets above. Estimate wall time as `budget / measured fps`, adding evaluation and startup costs. A 100k-step smoke run cannot validate a 5M-step forecast.

## Watching multiple policies

```powershell
python server.py --models models/ppo_s0_best.zip models/a2c_s0_best.zip models/dqn_s0_best.zip --delay 0.1
```

Choose a checkpoint from the browser dropdown to start a new bot game. The server recreates the environment from that checkpoint, preserving configuration even when observation/action spaces differ. The page shows algorithm, observation/action/reward settings, lines, pieces, score and return. Restart begins another game; switching back to player enables manual controls. Only checkpoints listed by the server can be selected.

## Validation and performance

```powershell
python -m unittest -v test_training test_rotation_learning test_server test_rl_modular
python benchmark_training.py --environment-only --env-steps 20000
python benchmark_training.py --timesteps 16384
cd frontend
npm run build
```

Tests cover seeded transitions, collision/line-clear behavior, numeric/object parity, hidden holes, primitive gravity and truncation, discounted potential telescoping, all 48 environment configurations, real parameter updates for all algorithms, save/reload/resume including DQN replay, subprocess workers, and Socket.IO checkpoint selection. Short training tests establish execution correctness, not convergence.

### Measured smoke results (2026-11-23)

One seed, 100,000 requested placement steps per algorithm, board observations, survival reward, no preview, four DummyVecEnv environments, one CPU thread, learning rate .0003. PPO used 512-step rollouts and four epochs; A2C used 32-step rollouts; DQN used the shared defaults (including four environments here, unlike the one-environment recommendation above). Final checkpoints were evaluated on 20 held-out seeds 20000-20019, capped at 500 pieces; none hit the cap.

| Policy | Mean pieces | Mean lines | Mean return |
| --- | ---: | ---: | ---: |
| Uniform random | 18.50 | 0.00 | 4.79 |
| PPO | 33.10 | 0.50 | 14.94 |
| A2C | 25.45 | 0.00 | 8.96 |
| DQN | 32.10 | 0.45 | 14.35 |

These are weak early policies, not converged agents or a statistically reliable algorithm ranking. Results, checkpoints, run settings, and a comparison plot are in `logs/modular-validation/` (gitignored). For immediate playback:

```powershell
python server.py --models logs/modular-validation/ppo/model.zip logs/modular-validation/a2c/model.zip logs/modular-validation/dqn/model.zip
```

A 20,000-placement storage benchmark on this machine measured 14,439 placements/s with object boards and 17,126 with uint8 boards, approximately 19% faster. This isolates environment stepping, not end-to-end training, and is a single timing measurement.

Implementation references: [SB3 2.6 DQN](https://stable-baselines3.readthedocs.io/en/v2.6.0/modules/dqn.html), [PPO](https://stable-baselines3.readthedocs.io/en/v2.6.0/modules/ppo.html), [A2C](https://stable-baselines3.readthedocs.io/en/v2.6.0/modules/a2c.html), and [RL evaluation guidance](https://stable-baselines3.readthedocs.io/en/v2.6.0/guide/rl_tips.html). The installed/pinned version is 2.6.0.
