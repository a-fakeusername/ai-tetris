next to try:
~~even higher exploration, or growing exploration~~
better heuristic and rl reward functions
try learning on dqn and others

## 1/1
### PPO
Changed rewards for both heuristic and rl at this point.
Notable changes: optimal teacher using genetic algorithm weights, superlinear line clear rewards

![](images/ppo_metric1-1.png)

Results from new heuristics is not great. Could be due to new teacher or line clear rewards
Nerfed line rewards from (1, 2.5, 4.5, 8) to (1, 2.2, 3.5, 5), temp0.1 might be too low now since values are larger.
Needa finetune these rl weights

lowk mid results
Can try learning without board-shaping rewards, idea is that rl is simpler, but might be sparser to learn



## 12/29-12/30
### PPO
![](images/ppo12-30.png)

For ppo 10M, temp 0.5:
pre2M, exploration 0.1 seems a lot more stable than no exploration pre5M, but still worse than no exploration pre2M
pre5M with exploration 0/0.02 seem about the same, 0.1 is still slightly worse

![](images/ppo_long12-30.png)
![](images/ppo_long_training12-30.png)

20M pre20M fast

Trained using fast (no lookahead) to get more pretraining. Moves have similar score by teacher, so use lower temperature.
Temperature 0.1 gives better distribution more focused on the best moves.
Should try .01 next, also haven't tried exploration with new settings yet (lower temp, more pretrain).

![](images/ppo_metric12-30.png)
With temp 0.01, performance is slightly worse, but we actually see a modest improvement when adding 0.1 exploration now.
Trying with 0.25 exploration and .5 linear growth exploration, results are poor.
However, training curves are very similar, so could just be variance. temp 0.01 actually has best training curve but worst performance, perhaps mismatch.

Afterwards, if in a good state (also depending on how good teacher is), we can run genetic on teacher weights

## 12/25
### DQN
![](images/dqn12-25.png)

best seems to just be training normally, potential doesn't have much difference
gets good performance at 10M-20M timesteps
pretraining dqn seems to have improvement on skill especially earlier on
dqfd performs bad but that might just be due to not pretraining long enough

### PPO
![](images/ppo12-25.png)

ppo seems to benefit a lot from pretraining
pretrain exploration seems kinda bad, could be explained by relatively short training time or pretraining
pretrain temp .5 is good
5M pretrain does significantly better than 1M, but there is a concerning dropoff at the start, maybe pretrain exploration helps?