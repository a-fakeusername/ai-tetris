# Tetris reinforcement learning laboratory

Train PPO, A2C, DQN or DQfD, tune the heuristic teachers with PyGAD, compare reproducible evaluations, and watch any checkpoint in the Vue client. Existing 227-input/40-action PPO checkpoints still load. The legacy heuristic and NEAT code remain available.

## Quick start

Use Python 3.12 and the pinned dependencies in `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
python -m unittest -v test_training test_rotation_learning test_server test_rl_modular test_rl_pretrain test_dqfd
python train.py --model RL --algorithm ppo --timesteps 1000000 --name ppo --no-plot
python server.py models/ppo_best.zip
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173 and switch **Current: player** to bot. Set `MODEL=RL` in `.env` for the server; training commands explicitly select RL. `MODE=DEV` enables Flask debug mode. A short run verifies the pipeline; it is not a trained expert.

### Docker Compose

From the repository root, run `docker compose up --build` and open http://localhost:8080. The backend uses CPU-only PyTorch and `requirements-server.txt`. Local training and notebooks use `requirements.txt`, which includes the server dependencies. BuildKit caches pip and npm downloads across builds.

Checkpoints are local files. To change the browser's model list, update the paths in the backend Dockerfile's `CMD` and the corresponding `!` entries in `.dockerignore`, then rebuild. Only those checkpoints are packaged. The two heuristic bots work without checkpoint files.

## Environment and experiment choices

This is a simplified classic-style 10x20 game: seven tetrominoes sampled independently and uniformly, line scores 40/100/300/1200 times level, no hold, wall kicks, combos, or T-spin bonuses. It is **not an exact NES simulator**: the randomizer, rotations, gravity timing, hard drop and 180-degree actions differ. The default agent sees only the current piece; `--preview` exposes one upcoming piece.

| Option | Representation | Tradeoff |
| --- | --- | --- |
| `--observation board` (default) | 200 occupancy cells + 10 normalized heights + 10 normalized per-column hole counts + 7 current-piece indicators | Preserves cavity positions; 227 floats before optional features. |
| `--observation features` | Heights, hole counts, current piece; 27 floats | Smaller MLP input, but different boards can look identical. This is a partially observed approximation. |
| `--preview` | Adds 7 next-piece indicators | Allows anticipatory placements; must be fixed across an algorithm comparison. |
| `--actions placement` (default) | Discrete(40): `rotation * 10 + leftmost occupied column` | One decision per piece; fast credit assignment. Rotates above the chosen column and drops vertically. It excludes slides/tucks and does not check a controller path from spawn. Out-of-range columns clamp; symmetric rotations alias, preserving old checkpoints. |
| `--actions primitive` | Discrete(8): left, right, down, hard drop, clockwise, counterclockwise, 180 degrees, wait | Adds normalized x/y and four rotation indicators to the observation. One gravity tick follows each action unless it already locks; down can descend two rows. Supports movement/rotation during descent, but learning has a longer horizon. |

All observations are in [0, 1]. Primitive decisions use fixed gravity, independent of the player's wall-clock fall speed. Waiting cannot stop gravity. Both observation modes use an MLP with two 256-unit hidden layers for new PPO, A2C and DQN models. Resumed models keep the architecture saved in the checkpoint. A factorized rotation/column action space was avoided because rotation changes which columns fit.

New training runs use uint8 boards instead of object arrays of color strings. Collision/drop geometry uses cached occupied cells and column heights; an RL placement does not simulate individual falling ticks. The frontend accepts numeric colors. The legacy object representation remains available through `EnvConfig(numeric_board=False)` for API compatibility. The old uneven-height heuristic incorrectly summed heights; it now computes adjacent height differences, so historical heuristic weights may need retuning.

`--max-steps N` imposes an optional decision limit. Time limits return `truncated=True`, while top-out returns `terminated=True`, allowing SB3 to bootstrap correctly. Zero (default) disables the limit. Do not confuse primitive decision counts with placed pieces.

## Tune the heuristic with PyGAD

```powershell
python train_genetic.py
python train_genetic.py --fast --generations 20 --population 16 --episodes 8 --max-pieces 2000 --output fast_weights.json
```

The default run optimizes one-piece expectimax. Use `--fast` for immediate placements. Both use the pretraining simulator with independent uniform pieces, no preview, vertical drops, post-clear boards and level-dependent game scoring. The fitness is **mean game score** over the same seeded games for every candidate. Evolution starts with the published weights, nearby variations and random candidates. Candidates keep the published coefficient signs and vector length to preserve the approximate score scale for pretraining.

By default, 12 candidates evolve for 10 generations with five games per candidate and a cap of 1,000 pieces per game. The trainer retains the published weights on a training tie. It compares the selected weights with the baseline on ten separate games and writes both results to `heuristic_weights.json`. Check the validation scores and cap counts before adopting a result. Increase `--max-pieces` when most games reach the cap. Use `--seed` to change the piece sequences and evolution seed.

To use the saved weights for pretraining, evaluations and the two built-in server teachers, set this variable before starting Python in the same terminal.

```powershell
$env:TETRIS_HEURISTIC_WEIGHTS = 'heuristic_weights.json'
python server.py models/ppo_best.zip
```

Unset it with `Remove-Item Env:TETRIS_HEURISTIC_WEIGHTS` to restore the published defaults on the next launch. Restart an existing notebook kernel after changing the setting. The separate legacy ten-weight `best_weights.txt` is untouched. The older `python train.py --model HEURISTIC` entry point forwards to the new trainer.

## Rewards

RL reward modes use the per-placement bonus in `LINE_REWARDS`. Custom PyGAD weights scale that bonus. Game points and level progression are separate.

Both teachers use [Yiyuan Lee's genetic algorithm weights](https://codemyroad.wordpress.com/2013/04/14/tetris-ai-the-near-perfect-player/) independently of RL bonuses. They score the final board after clearing rows. One-piece lookahead counts lines across both placements, so two singles and one double earn the same line bonus. Bumpiness is the sum of absolute differences between adjacent column heights.

`score = .760666 * lines - .510066 * total_height - .356630 * holes - .184483 * bumpiness`

New RL runs default to `--reward heuristic`. Each nonterminal lock earns `1 + bonus + clip(D_before - D_after, -.5, .5)`, where `D = .15 * holes + .03 * bumpiness`. A terminal decision earns `-5 + bonus`. Intermediate primitive actions earn zero.

Resumed models keep their saved reward mode and use the new bonuses for future transitions. Existing replay buffers retain their recorded rewards. The survival and potential modes use `C(board) = .05 * sum(heights) + .5 * holes + .05 * bumpiness`.

* With `--reward survival`, each nonterminal lock earns `1 + bonus + clip(C_before - C_after, -.5, .5)`. A terminal decision earns `-5 + bonus`. Intermediate primitive actions earn zero.
* With `--reward lines`, the reward is the placement bonus alone.
* With `--reward potential`, the reward is `bonus + gamma * Phi(next) - Phi(current)`, with `Phi=-C` and terminal Phi=0. The algorithm and shaping share `--gamma`. Truncations retain their potential for bootstrapping. The discounted shaping terms telescope, including any terminal refund or small rewards while gravity advances. Feature observations still hide board detail, so the fully observed policy-invariance argument does not directly apply to that approximation.

Reward totals are only comparable within the same reward/action/gamma configuration. Use held-out **lines and pieces** to compare different rewards. Drop-score bonuses also differ between primitive and placement play, so score alone is a poor cross-mode comparison.

## Algorithms and reproducible runs

Algorithms live in `rl_algorithms.py`; the game configuration is `EnvConfig` in `tetris_game.py`. Training, evaluation, and server playback share the registry and checkpoint metadata. SB3 ZIPs embed the algorithm, schema version, and complete environment configuration. Incompatible resume settings are rejected even if spaces have the same size.

```powershell
python train.py --model RL --algorithm ppo --timesteps 5000000 --seed 0 --name ppo_s0 --no-plot
python train.py --model RL --algorithm a2c --n-steps 32 --timesteps 5000000 --seed 0 --name a2c_s0 --no-plot
python train.py --model RL --algorithm dqn --n-envs 1 --learning-rate 0.0001 --timesteps 5000000 --seed 0 --name dqn_s0 --save-replay-buffer --no-plot
```

* **PPO** is the starting point: clipped updates, gamma .995, GAE .95, four optimizer epochs, KL stopping, entropy coefficient .01. Placement PPO also adds entropy over physically distinct orientations, preventing column-only exploration from satisfying all exploration pressure.
* **A2C** is a simpler on-policy comparison with a single update per rollout and entropy .01. Use shorter rollouts such as `--n-steps 32`; the CLI's shared default is 512. It can be noisier and more sensitive to rollout length and learning rate.
* **DQN** reuses transitions through a 100,000-transition replay buffer, starts updates after 10,000 decisions, uses a target network updated every 2,000 transitions (rounded for vector environments), and epsilon decays from 1 to .05 over the first 30% of the requested training horizon. It performs one gradient update every four vector steps. Increasing `--n-envs` reduces optimizer updates per collected transition, so start with one environment. This is SB3 **vanilla DQN**, not Double/Dueling/Rainbow DQN. `--buffer-size`, `--learning-starts`, and `--batch-size` expose replay tuning.

The global default learning rate is .0003; the DQN example deliberately overrides it. The default is four in-process environments and one PyTorch CPU thread. Small networks often spend more time coordinating threads/processes than computing. Benchmark before using `--vec-env subproc` or more `--torch-threads`. PPO/A2C complete full rollouts, so actual steps can exceed the requested budget. PPO batch size should divide `n_envs * n_steps`.

Repeat comparisons with training seeds 0, 1, and 2. Keep reward, observation, preview, evaluation seeds, and caps identical. Choose a shared `--name` for each experiment. The trainer prints the actual paths, including any suffix added to avoid overwriting previous runs.

### DQfD with expectimax demonstrations

```powershell
python train.py --algorithm dqfd --pretrain-steps 10000 --timesteps 1000000 --n-envs 1 --save-replay-buffer --no-plot
python rl_evaluation.py models/dqfd_1M_pre10k_best.zip
python train.py --model-file models/dqfd_1M_pre10k.zip --replay-buffer models/dqfd_1M_pre10k_replay.pkl --timesteps 500000 --n-envs 1 --save-replay-buffer --no-plot
```

This adaptation of [Deep Q-learning from Demonstrations](https://arxiv.org/abs/1704.03732) uses one-piece expectimax as the expert. It uses the same 256×256 network and placement actions as the DQN example. The example commands assume fresh output names.

1. Collect expectimax transitions, including actual game rewards. Without a replay file, DQfD defaults to 10,000 demonstrations. These steps are separate from the online budget. With `--pretrain-exploration`, random moves contribute to TD learning but receive no expert margin loss or expert priority bonus. Saved replay preserves this distinction.
2. Train offline with prioritized sampling for `--n-epochs` passes (default 4, each drawing roughly one dataset's worth of samples with replacement). The objective combines one-step and up-to-ten-step Double DQN targets, a 0.8 margin on expert actions, and L2 regularization. DQfD does not use the softmax temperature.
3. Continue online with the same objective. Only expert transitions receive the margin loss. Sampling uses absolute one-step TD error with a priority bonus for demonstrations, exponent 0.6 and importance correction exponent 0.4. Check `train/demo_fraction` and `train/margin_loss` in progress.csv. Exploration starts at 0.2 and decays to 0.05. Random warmup defaults to zero.

The online ring uses `--buffer-size`. Permanent demonstrations use additional memory proportional to the demonstration count. Save replay to retain both pools and priorities for the final checkpoint. When resuming with replay, DQfD reuses the demonstrations unless you explicitly request additional ones with `--pretrain-steps`. Without replay it generates a fresh set. Evaluation, the notebook and server playback need only the checkpoint ZIP.

### Optional expectimax pretraining for DQN, PPO and A2C

```powershell
python train.py --algorithm dqn --timesteps 1000000 --pretrain-steps 30000 --n-envs 1 --no-plot
```

This runs 30,000 imitation steps followed by 1,000,000 DQN steps. The same option works with PPO and A2C. Use placement actions. The default is 0 (ordinary RL). The Python equivalent is `run_rl(algorithm='dqn', total_timesteps=1_000_000, pretrain_steps=30_000, n_envs=1)`.

* For each distinct drop the teacher finds the best follow-up for each of the seven possible next pieces and averages those scores. With `--preview` it considers only the visible next piece. It rewards cleared lines and penalizes height, holes, unevenness and top-outs. Search branches do not consume training steps.
* By default the teacher plays its best move. The actor or DQN learns from all distinct placements using cross-entropy against `softmax(expectimax_scores / temperature)`. Equivalent action codes share one representative. The default `--pretrain-temperature 1.0` uses the original score scale. Lower values concentrate probability on stronger moves and higher values spread it more evenly.
* For all four algorithms, `--pretrain-exploration 0.1` gives each pretraining decision a 10% chance of sampling uniformly from distinct unmasked placements, including the best move. The probability ranges from 0 to 1 and defaults to 0. The sampler uses its own seeded random stream. Softmax targets still come from expectimax, and online exploration settings stay unchanged.
* Console agreement compares the model's top choice with the teacher's before each batch update, both cumulatively and since the previous report. This measures agreement on training states. The teacher stops at the handoff. DQN synchronizes its target network and keeps demonstrations out of replay. Its normal replay warmup still applies, so keep `--learning-starts` below the RL budget for short runs.
* After training finishes, runs with pretraining display marginal accuracy before the RL plots unless you pass `--no-plot`. Each point shows teacher agreement since the previous report (`new_agreement`). Use a smaller `--log-interval` for more points.
* Use a nonnegative integer for `--pretrain-steps`. After pretraining, the final RL rollout shortens to fit the RL budget, rounded up to a whole vector step (use one worker for exact counts). On resume, both budgets apply to the new invocation. Omit the flag to continue with pure RL.
* `run.json` records both budgets. Evaluation, checkpoint timesteps, exploration schedules and RL logs count only RL steps. Search can take much longer per step than RL, especially without preview.

### Growing pretraining exploration

Add `--pretrain-exploration-growing` to increase the random placement probability linearly across the entire demonstration budget. For example, `--pretrain-exploration 0.2 --pretrain-exploration-growing` starts at 0%, reaches 10% halfway through and ends at 20%. Game resets do not restart the schedule. A single demonstration uses 0%. Without the flag the probability stays constant.

This works with both teachers and all four algorithms. It applies only to newly collected demonstrations. Automatic names end in `_explore0.2_growing` for the example above. With zero exploration or no new demonstrations, the flag has no effect on behavior or naming.

### Fast pretraining

```powershell
python train.py --algorithm ppo --timesteps 10000000 --pretrain-steps 1000000 --pretrain-fast --name 12-30/ --no-plot
```

Add `--pretrain-fast` (Python `pretrain_fast=True`) to apply the [heuristic score](#rewards) immediately after placing the current piece and clearing lines. The teacher skips all next-piece search, even with preview enabled. Omitting the flag keeps one-piece expectimax.

This applies to PPO, A2C, DQN and new DQfD demonstrations. Temperature, exploration and online RL keep their existing behavior. Agreement is measured against the selected teacher. Automatic names include `_fast` immediately after the pretraining count when collecting new samples. The example writes `models/12-30/ppo_10M_pre1M_fast.zip` and `logs/12-30/ppo_10M_pre1M_fast/`. An explicit full run name still takes precedence.

### Shared model and log names

```powershell
python train.py --algorithm ppo --timesteps 10000000 --name 12-30/ppo_10M --no-plot
```

This creates `models/12-30/ppo_10M.zip`, `models/12-30/ppo_10M_best.zip` when evaluation is enabled, and `logs/12-30/ppo_10M/`. Use `12-30/ppo_10M` in the notebook's model list. The equivalent Python argument is `run_rl(name='12-30/ppo_10M', total_timesteps=10_000_000)`.

Supply a relative path under both roots. A trailing slash, as in `--name 12-30/`, keeps the automatic name inside that folder. Omit `--name` to use the automatic name at the top level. The separate `--output-file` and `--log-dir` overrides remain available when `--name` is omitted.

### Automatic naming

The DQN pretraining example writes `models/dqn_1M_pre30k.zip`, the best evaluation checkpoint at `models/dqn_1M_pre30k_best.zip`, and logs under `logs/dqn_1M_pre30k/`. Repeated runs add `_2`, `_3`, and so on to the shared name. The optional replay buffer uses the same name with `_replay.pkl`.

Names use the requested RL steps for this invocation, including on resume. A run without pretraining uses just the algorithm and RL budget, such as `dqn_1M` or `ppo_250k`. Enter whole numbers on the command line. Names abbreviate thousands with `k` and millions with `M`, preserving fractions such as `1.5M`. Override either path independently with `--output-file` or `--log-dir`. The same defaults apply to `run_rl()`.

With `--reward potential`, the trainer adds `_pot` after the algorithm in default checkpoint and log names, such as `dqn_pot_1M` or `dqn_pot_1M_pre30k`. Resuming a potential-reward checkpoint keeps this tag automatically.

With softmax pretraining, `--pretrain-temperature 0.5` adds `_temp0.5` to the run name, for example `dqn_pot_1M_pre30k_temp0.5`. The trainer omits this suffix at temperature 1, without pretraining, and for DQfD.

When collecting new pretraining steps with nonzero exploration, the trainer appends the probability to the default checkpoint and log names, for example `dqn_pot_1M_pre30k_temp0.5_explore0.1` or `dqfd_1M_pre10k_explore0.1`.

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
* `pretraining.csv` records top-choice agreement with the teacher before each optimizer update, summarized every `--log-interval` samples and at the end of pretraining. `overall_agreement` covers all samples so far and `new_agreement` covers only the samples since the previous report. Both are fractions from 0 to 1, with match and sample counts alongside them. For DQfD, `samples` counts offline replay draws across epochs, including repeats. Only expert-labeled draws enter agreement counts. A blank rate means there were no eligible samples. Online RL leaves this file unchanged.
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

Choose a policy from the **Bot** dropdown to start a new game. The server lists the configured checkpoints first, then two built-in options that need no model files. **Fast heuristic** scores each immediate placement. **1-lookahead expectimax** averages the best follow-up across all seven possible next pieces. Both use placement actions without preview and follow the server's `--delay` setting.

Selecting a checkpoint restores its saved environment settings. Restart keeps the selected bot. Switching back to player enables manual controls.

## Validation and performance

```powershell
python -m unittest -v test_training test_rotation_learning test_server test_rl_modular
python benchmark_training.py --environment-only --env-steps 20000
python benchmark_training.py --timesteps 16384
cd frontend
npm run build
```

Tests cover seeded transitions, collision/line-clear behavior, numeric/object parity, hidden holes, primitive gravity and truncation, discounted potential telescoping, all reward and observation combinations, real parameter updates for all algorithms, save/reload/resume including DQN replay, subprocess workers, and Socket.IO checkpoint selection. Short training tests verify execution. Assess convergence on longer runs.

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
