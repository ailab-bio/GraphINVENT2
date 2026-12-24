# The pooled molecular-glue ensembles

Fitted 2026-10-27 by `experiments/surrogate_mg_optimization/fit.sh`. Every
number here comes from the `.log` beside it.

**Pooled the same way as the degraders**, and for glues it is not a refinement
but the only way a fit exists at all: the three panel targets hold 30, 49 and
10 distinct labeled compounds, every one below the ~100-compound floor. The
target is selected at scoring time by the POI one-hot in the input, cell line
carries an `unspecified` reading the model is trained on, and two schemes are
reported from the one ensemble. The seen-target scheme is grouped by
whole-molecule **scaffold** rather than warhead, because a glue has no
warhead.

## The verdict: all four fits fail, and nothing is wired to them

| fit | scheme | R^2 across folds | folds beating baseline |
|---|---|---|---|
| pDC50 | scaffold | +0.238 (0.512) | **4 of 5** |
| Dmax | scaffold | +0.176 (0.185) | **4 of 5** |
| pDC50 | poi | -1.554 (3.160) | **2 of 5** |
| Dmax | poi | -0.032 (0.221) | **2 of 5** |

By this repository's rule a fit that fails to beat its baseline is reported as
a failed fit rather than used as a reward, so none of these is a reward.
`mg_goal_directed` is untouched and still scores on its one-versus-rest
chemotype-selectivity classifier, which is a different objective and not a
potency model.

Pooling worked as machinery and did not rescue the data. That is the result.

## Why Dmax cannot be modeled at all

The glue Dmax label has a **negative** noise ceiling: within-(compound, target)
replicate disagreement is 0.268 against a total label spread of 0.226. Two
measurements of the same compound against the same target differ by as much as
two measurements drawn at random, so the label carries no reproducible signal
and no model of it can explain anything. A positive held-out R^2 on it is
fitting noise. This is a data problem and no amount of pooling or featurization
addresses it.

## pDC50, grouped by scaffold

117 rows, augmented to 172 (55 duplicated with
`cell_line=unspecified`), 57 scaffold groups. Across folds
RMSE 0.915 (0.147)   margin 0.229 (0.264)   R^2 +0.238 (0.512). Label-noise ceiling 0.413.

    GSPT1                  n=   62  RMSE 0.664  label SD 0.479  R^2_within -0.923  <- no better than this target's own mean
    VAV1                   n=   49  RMSE 1.135  label SD 1.079  R^2_within -0.106  <- no better than this target's own mean
    WIZ                    n=   30  RMSE 0.602  label SD 0.333  R^2_within -2.281  <- no better than this target's own mean
    CSNK1A1                n=   11  RMSE 0.562  label SD 0.614  R^2_within +0.161
    IKZF1                  n=    6  RMSE 1.543  label SD 0.713  R^2_within -3.685  <- no better than this target's own mean
    ZBTB16                 n=    4  RMSE 1.436  label SD 1.351  R^2_within -0.128  <- no better than this target's own mean
    BRD4                   n=    4  RMSE 1.023  label SD 0.280  R^2_within -12.392  <- no better than this target's own mean
    IKZF3                  n=    2  RMSE 1.924
    CDK12                  n=    2  RMSE 0.361

**median -0.923 over 7 targets, 6 of them no better than their own mean.**

Six of seven targets are no better than predicting their own mean. The one
positive fold average is carried by between-target variance, which is worth
nothing inside a campaign where the target is fixed.

## Dmax, grouped by scaffold

188 rows, augmented to 314, 93 scaffold groups.
Across folds RMSE 0.202 (0.008)   margin 0.023 (0.024)   R^2 +0.176 (0.185).

    GSPT1                  n=   80  RMSE 0.260  label SD 0.280  R^2_within +0.142
    IKZF2                  n=   74  RMSE 0.081  label SD 0.079  R^2_within -0.062  <- no better than this target's own mean
    VAV1                   n=   49  RMSE 0.258  label SD 0.241  R^2_within -0.147  <- no better than this target's own mean
    CSNK1A1                n=   49  RMSE 0.170  label SD 0.169  R^2_within -0.015  <- no better than this target's own mean
    WIZ                    n=   28  RMSE 0.020  label SD 0.033  R^2_within +0.617
    MYC                    n=   18  RMSE 0.144  label SD 0.145  R^2_within +0.017
    SIRT6                  n=   10  RMSE 0.420  label SD 0.328  R^2_within -0.647  <- no better than this target's own mean
    IKZF1                  n=    6  RMSE 0.120  label SD 0.116  R^2_within -0.057  <- no better than this target's own mean

**median -0.036 over 8 targets, 5 of them no better than their own mean.**

Read against the dead label above: these numbers describe fitting noise.

## The unseen-target estimate

- pDC50, POI grouped over 9 groups: RMSE 1.327 (0.623)   margin -0.124 (0.454)   R^2 -1.554 (3.160), 2 of 5 folds beating baseline.
- Dmax, POI grouped over 8 groups: RMSE 0.227 (0.049)   margin -0.001 (0.022)   R^2 -0.032 (0.221), 2 of 5 folds beating baseline.

No ability to score an unseen glue target, which is what `mg_conditional_esm2`
would need. With 10 canonical POIs on 117 pDC50 rows, five POI-grouped folds
hold out one or two proteins each and the estimate is itself very noisy; the
SD of 3.160 on the pDC50 arm says so.

## What would change this

More labeled glue compounds, which is what MolGlue-DB is for and why
`AGENTS.md` lists it as blocked. Nothing in the modeling is the limiting
factor here.
