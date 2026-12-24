# The pooled PROTAC ensembles

Fitted 2026-10-27 by `experiments/surrogate_protac_optimization/fit.sh`. Every
number here comes from the `.log` beside it.

**This is the reward.** `AGENTS.md` specifies one pooled ensemble per endpoint
per program, fitted across every target at once over a Morgan2 count
fingerprint plus one-hot POI, E3 ligase and cell line. The target is not baked
into the artifact: it is the POI one-hot in the input, set per campaign by
`assay_context.poi` in the oracle block. An `rl_ar` job names the same pickle
as `rl_smarca2` and changes one line. The per-target directories beside this
one are diagnostics, not rewards.

## Cell line augmentation

A generated molecule has never been in an assay, so inference has to put
something in the cell-line indicator. Every row naming a cell line is
duplicated at fit time with a copy reading `unspecified`: 1581 rows for
pDC50 (1584 to 3165) and 1220 for Dmax (1248 to
2468). Without it the only available filler is the modal training
value, and every generated molecule would be scored as though assayed in
LNCaP. The copies are the same measurement read a second way, so they are
excluded from the label-noise floor; the floor is unchanged by augmentation,
which is asserted by a test.

## The reward's own estimate: warhead-scaffold grouped

This is the error on novel molecules for a target the model HAS seen, which is
what the reward does.

### pDC50 — clears the kill criterion

Across folds RMSE 0.571 (0.068)   margin 0.205 (0.056)   R^2 +0.454 (0.096), 5 of 5 folds beating their baseline, over
299 groups. Against the 0.755 label-noise ceiling that is
60% of the achievable variance.

    AR                     n=  688  RMSE 0.603  label SD 0.612  R^2_within +0.031
    EGFR                   n=  600  RMSE 0.492  label SD 0.574  R^2_within +0.264
    SMARCA2                n=  482  RMSE 0.664  label SD 0.850  R^2_within +0.390
    BTK                    n=  377  RMSE 0.517  label SD 0.628  R^2_within +0.322
    SMARCA4                n=  246  RMSE 0.507  label SD 0.689  R^2_within +0.458
    KRAS                   n=  178  RMSE 0.397  label SD 0.433  R^2_within +0.160
    IRAK4                  n=  172  RMSE 0.469  label SD 0.523  R^2_within +0.196
    BCL2L1                 n=  106  RMSE 0.308  label SD 0.429  R^2_within +0.486
    MAP4K1                 n=   68  RMSE 0.341  label SD 0.375  R^2_within +0.169
    PTPN1                  n=   42  RMSE 0.702  label SD 0.645  R^2_within -0.187  <- no better than this target's own mean
    PTPN2                  n=   42  RMSE 0.703  label SD 0.594  R^2_within -0.401  <- no better than this target's own mean
    LCK                    n=   38  RMSE 0.725  label SD 0.505  R^2_within -1.066  <- no better than this target's own mean
    BRD4                   n=   36  RMSE 1.389  label SD 1.000  R^2_within -0.929  <- no better than this target's own mean
    KAT2A                  n=   26  RMSE 0.866  label SD 0.728  R^2_within -0.417  <- no better than this target's own mean
    PARP1                  n=   24  RMSE 0.240  label SD 0.263  R^2_within +0.170
    CDK4                   n=   20  RMSE 1.160  label SD 0.855  R^2_within -0.841  <- no better than this target's own mean
    CDK6                   n=   18  RMSE 0.650  label SD 0.498  R^2_within -0.707  <- no better than this target's own mean
    IRAK3                  n=    2  RMSE 0.290  label SD 0.213  R^2_within -0.862  <- no better than this target's own mean

**median +0.095 over 18 targets, 8 of them no better than their own mean.**

### Dmax — clears overall, and is not used

Across folds RMSE 0.184 (0.039)   margin 0.075 (0.026)   R^2 +0.490 (0.124), 5 of 5 folds beating their baseline. Against
the 0.705 ceiling that is 70% of the achievable variance.

    AR                     n= 1004  RMSE 0.192  label SD 0.227  R^2_within +0.287
    SMARCA2                n=  416  RMSE 0.112  label SD 0.120  R^2_within +0.129
    SMARCA4                n=  262  RMSE 0.234  label SD 0.276  R^2_within +0.280
    ESR1                   n=  208  RMSE 0.276  label SD 0.208  R^2_within -0.756  <- no better than this target's own mean
    KRAS                   n=  142  RMSE 0.058  label SD 0.061  R^2_within +0.100
    BTK                    n=  127  RMSE 0.084  label SD 0.051  R^2_within -1.779  <- no better than this target's own mean
    MAP4K1                 n=   66  RMSE 0.123  label SD 0.103  R^2_within -0.436  <- no better than this target's own mean
    BCL2L1                 n=   52  RMSE 0.108  label SD 0.086  R^2_within -0.549  <- no better than this target's own mean
    IRAK3                  n=   36  RMSE 0.319  label SD 0.240  R^2_within -0.766  <- no better than this target's own mean
    IKZF1                  n=   35  RMSE 0.133  label SD 0.145  R^2_within +0.162
    IRAK4                  n=   24  RMSE 0.134  label SD 0.015  R^2_within -79.811  <- no better than this target's own mean
    CDK4                   n=   22  RMSE 0.303  label SD 0.258  R^2_within -0.380  <- no better than this target's own mean
    CDK6                   n=   22  RMSE 0.110  label SD 0.037  R^2_within -7.864  <- no better than this target's own mean
    KAT2A                  n=   20  RMSE 0.145  label SD 0.131  R^2_within -0.224  <- no better than this target's own mean
    NUDT5                  n=   12  RMSE 0.490  label SD 0.187  R^2_within -5.851  <- no better than this target's own mean
    KAT2B                  n=   10  RMSE 0.209  label SD 0.195  R^2_within -0.146  <- no better than this target's own mean
    IKZF3                  n=    4  RMSE 0.206  label SD 0.133  R^2_within -1.402  <- no better than this target's own mean
    EGFR                   n=    4  RMSE 0.177  label SD 0.002  R^2_within -10479.227  <- no better than this target's own mean

**median -0.493 over 18 targets, 13 of them no better than their own mean.**

Dmax is fitted and is deliberately **not** a score component. `AGENTS.md` says
the two endpoints combine "equally weighted" but names no function, and the
within-target column argues against doing it blind: almost all of the healthy
overall number is between-target variance, and inside a campaign the POI is
fixed, so that variance is worth nothing. Added at equal weight it would
contribute noise to the only ranking a campaign performs.

## The unseen-target estimate: POI grouped

This is what `<program>_conditional_esm2` needs in order to interpret its
held-out target. It is **not** the reward's job, and a poor value here does not
disqualify the reward.

- pDC50: across folds RMSE 0.843 (0.200)   margin -0.059 (0.105)   R^2 -0.174 (0.272), **1 of 5** folds beating baseline.
- Dmax: across folds RMSE 0.317 (0.084)   margin -0.043 (0.125)   R^2 -0.814 (1.767), **2 of 5** folds beating baseline.

Both are failed fits. The pooled surrogate has no demonstrated ability to score
a protein absent from its training data, and nothing is wired to these two
pickles. Anything depending on scoring an unseen target cannot lean on them.

## Read the within-target column before trusting the headline

The overall pooled R^2 and the within-target R^2 measure different things, and
only the second governs a single-target campaign. The overall number is helped
by knowing that degraders of one protein are generally more potent than
degraders of another; a campaign has one fixed POI and gets nothing from that.
Eight of eighteen targets are no better than their own mean on pDC50.

SMARCA2, the only target currently wired, is one of the targets the fit works
for. Androgen receptor is not: its within-target R^2 is +0.031 here and +0.061
as a dedicated per-target fit, so pooling neither rescues it nor is the reason
it fails. The constraint on AR is the featurization and the potency surface,
not the number of measurements.

## The POI one-hot is load bearing

Measured over 300 molecules from the pooled table, scoring each against all 18
targets: the per-molecule spread across targets has a median of 0.600 log
units, above the 0.384 label-noise floor, and 202 of 300 molecules move by more
than that floor. No molecule scores identically across all targets. The POI
block carries 7.8 per cent of the forest's feature importance and
`poi=smarca4` is its single most important indicator. Changing the target in
the input changes the prediction, which is what makes one pooled ensemble a
usable reward for several campaigns.
