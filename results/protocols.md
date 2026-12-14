# Numerical protocols

## Drift simulations

For Tanh-20 and Tanh-3 the independent oscillator coordinates solve
$dX=V\,dt$, $dV=(-2\omega V-\omega^2X)\,dt+2\omega^{3/2}\,dW$
with frequencies $0.4,0.4,2$. For Arrhenius both $Z$ coordinates have
frequency $0.4$. The input position $D$ has velocity $V_D$ satisfying
$$
 dV_D=[0.7\{0.8\tanh(Z_1+0.5 Z_2)-D\}-1.4V_D]dt
       +0.98\,dW_D .
$$
The background is
$0.5\tanh\{1.5\sin(2Z_1+Z_2)-1.2\cos(Z_1-2Z_2)\}
 +0.3\sin(2Z_1Z_2)$.
The scalar simulator determines dependence through the moving center
of $D$. The generic correlation argument in the simulation driver
is used in the multiparameter designs only.

The evaluation paths use seeds 742000--742049, 742100--742149 and
742200--742249 for Tanh-20, Tanh-3 and Arrhenius. For iterative DML
we divide increments by $h$ and fit two regressions with standardized
inputs and targets. Each has three hidden layers of width 128 and
SiLU activations. We refit from scratch for 100 epochs per network
using AdamW, learning rate 0.001, weight decay
$10^{-4}$ and minibatches of up to 1024 observations. The optional
penalty adds 0.001 times the sum of squared weight entries, excluding
biases, to each standardized mean squared loss. We add $I/N$ to the
Gauss--Newton matrix in drift units and project updates onto $[0.1,8]$.
We make ten updates and refit at the endpoint for diagnostics. No new
scalar path required clipping of an iterative DML update.

## Evaluation paths

The restoring drifts are unbounded on $\mathbb R$. A finite burn-in
does not guarantee stationarity, and the class complexity and rate
assumptions have not been verified for the fitted networks.
For the Arrhenius comparison the fixed spacing is $0.028928119501548284$.
The 50 evaluation paths per design are separate from those used to
choose the settings.

## Joint NN

The fixed comparison starts at 1.2 with learning rate 0.01 for the structural parameter. The tuning grid crosses starts of 1.2 and the physics-only estimate with learning rates of 0.01 and 0.03. Each run supplies checkpoints at 100, 300, 1000 and 2200 epochs. See the [full grid](../paper/generated/joint.tex) and [training curves](../paper/generated/budget.pdf).

## Other estimators

The series profile fit projects residuals onto the complement of a
basis comprising an intercept, cubic marginal splines with six knots
and 24 random Fourier features of standardized $Z$. The sieve minimum distance comparison additionally
uses the state, input and covariates and 64 random features of these
variables as instruments. It minimizes the projected residual norm
after eliminating the same nuisance basis in orthonormal instrument
coordinates. This is a finite sieve implementation of the conditional
moment approach. Additive backfitting uses centered marginal spline projections with
shrinkage 0.95 per component update.

## Paired evaluation

The paired comparison uses the extra penalty only for Tanh-20, as specified before evaluation.
When we select the Joint NN configuration on even seeds and test on
odd seeds, the held-out RMSEs (iterative DML, Joint NN) in percent are
$(2.26,2.08)$, $(2.11,1.85)$ and $(2.37,2.12)$ in the order Tanh-20, Tanh-3 and Arrhenius.
Reversing the roles gives $(2.27,1.99)$, $(1.89,1.96)$ and $(2.24,2.08)$.
These are sensitivity checks using the existing replicates.

## Building data

Each reference averages ten environment-specific no-intercept least
squares fits to paired interventions with matching initialization and
weather. There are six intervention windows, four doses and two
deterministic repeats per environment. We use the reference only for
evaluation. For configurations 20261130, 20261201, 20261203, 20261204
and 20261205 the numbers of heating intervals are 46040, 44526, 70928,
65433 and 79970. Separately initialized days in this application differ
from the single stationary path in the theory.

Both nuisance fits receive 12 external features per observation.
The three observations at lags of 1800, 600 and 0 seconds are carried forward on the five-second grid. The MLP flattens this grid and has three hidden layers of
width 128. The reported model uses dropout 0.1 and AdamW with learning rate
0.00015, weight decay 0.001 and batch size 256. A training-side day
selects an epoch up to 12 with patience three. We refit from scratch
on the available training rows.

The building model is linear in its seven coefficients, so the
partialling-out formula in the introduction permits
a direct estimate. We use the fixed ten-step estimate from the three-point MLP (archive key `mlp3_fixed`). Other fits remain in the raw archive. The
derivative regression is fitted once. The response regression is
refitted at each iterate, which can differ in finite samples from
combining two fixed fits when the learner is nonlinear in its training
responses. We start at zero and weight the two original fold groups equally, including
in the full-data fit. The ridge in increment units is $25I/N$.


The forest comparison uses random forests to
partial out covariates. For natural-operation prediction we fit a
gradient boosting regression to training
residuals for each candidate vector
and evaluate on separate observations. Paired errors use differences
of observed increments minus the corresponding design differences
times the estimated vector. We accumulate these errors within each
environment and intervention pair.
