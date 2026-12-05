# T3 budget curve protocol

## Question

What is the smallest tested amount of reward-free play that lets each of two simulated target arms use the same fleet's heads to reach goals safely?

## Design

- Pilot seed 30 exercises the code with shorter training and fewer episodes. Only seeds 31 and 32 count toward the verdict. This protocol was specified before running any T3 seed.
- For each seed, train donors A2 and B3 on 1,000 trajectories each, build the standard KeyRing once, and freeze it. Log the donor gate and its selected members, including the core fallback to all members if both are rejected. D5 and F6 are the prespecified held-out targets. Report both, including gate failures.
- Train a fresh world model per target and budget using 25, 50, 100, 250, 500, or 1,000 trajectories of 40 steps each. Fix 3,000 model updates at every budget. Use split world/body latents, eight world dimensions, two end-effector dimensions, group-balanced reconstruction and calibration whitening. Calibration is an additional fixed cost (2,048 whitening poses, 512 key-fit poses from the standard 1,024, and 1,000 check poses). The budget measures play transitions only.
- Use the standard calibration seeds 777/333/444 for whitening, fitting and checking. Report the worst entity median read-back error across goal, hazard and end-effector position. The gate passes at error ≤ 0.10.
- Compare the ring's keyed value/clearance heads (zero target task labels) against heads trained on every labelled state from the target's same play budget. Train both sets of heads for 3,000 steps. Measure value R² on the core independent 200-trajectory test split.
- For each target and seed, generate 200 tasks once, using seed 555 + 100 × seed + target index (D5=0, F6=1). Reset the planner RNG to the model seed for both conditions and every budget. Use 256 candidates, horizon 3, 80 steps, penalty 10 and margin 0.08. Run both conditions even if the key fails the gate. Save successes, hazard hits and final distances per episode.

## Decision

A cell works if it passes the gate, keyed value R² ≥ 0.80, keyed success ≥ 50%, and keyed success is at most 10 percentage points below the own-label baseline. These are lane-specific practical thresholds. Report the lowest tested budget that works on both targets and both seeds at that budget and all larger tested budgets. If none qualifies, report no qualifying budget. Plot success by target and budget with both methods and retain individual seed results. This is a descriptive simulated-arm benchmark.

The warm-start and puck extensions are outside this first experiment. No pilot result enters the decision.
