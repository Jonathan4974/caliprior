# RA-L Upgrade Plan — from `paper.pdf` to the audit+fix paper

---

## §0 One organizing principle (this is the paper)

**The gauge splits the prior's error statistics into two halves, and the identifiability result prescribes what to do with each:**

```
observable from residuals          unobservable from residuals
(per-pixel σ, per-keyframe         (ONE direction: global metric scale)
 relative scale, shape)
        │                                   │
        ▼                                   ▼
 estimate online,                    cannot be estimated from
 validate by consistency (NIS)       innovations — GATE it (dispersion
                                     trust gate) and ANCHOR it (sparse
                                     external metric reference)
```
7
The identifiability proposition (§3.2 of the draft, promoted) is the theorem that says which side each error component lives on. The adaptive-σ ladder (new, §3 below) is the constructive method for the left side; the trust gate + trajectory anchor (existing) are the constructive method for the right side. Without this principle the contributions read as a list; with it, every experiment is an instance of one claim: **metric trust in an FM depth prior is a property of the (model, estimator, anchor) triple, and the estimator can only certify the part the gauge lets it see.**

**Wording trap (advisor-flagged, load-bearing)**: never frame the adaptive-covariance work as *recovering scale*. A metric factor wired without normalization makes the estimator ADOPT the teacher's scale — innovations stay small and NIS looks consistent even at 30% scale error, because the bias is absorbed into the gauge, not detected. Adaptation certifies only the observable part. This is exactly WHY the gate needs a prior-free reference (r_init) and why the gate and the ladder do not overlap. State this in the method section before a reviewer states it for us.

## §1 Contribution map (existing vs to-build)

| # | Contribution | Status | RA-L role |
|---|---|---|---|
| C1 | Identifiability audit: gauge null-direction certificate + universal/vehicle split + metric-factor arm | certificate EXISTS; split MISSING; factor arm MISSING | the theorem + the reusable audit tool |
| C2 | Dispersion trust gate (consumption-relative, vs model confidence 0.92-vs-0.44) | EXISTS; n thin; blind spot untested | right-side method |
| C3 | Innovation-adapted σ on a wired metric-depth factor, NIS-validated, vs frozen treatments | MISSING — the build | left-side method; the Scalix delta; verified-unclaimed (NOVELTY_CHECK_V5 C2/C3) |
| C4 | Gate→anchor protocol, catastrophe-prevention framing | EXISTS; framing fix needed | the deployable recipe |

## §2 Step 0 — before promising any timeline

**Ask the student what blocked the factor wiring** ("all injection external, no edits to the SLAM code"). HI-SLAM2 already carries a prior-depth term with per-keyframe scale (JDSA / dscales, `track_frontend.py:42,88`), so the change is remove-normalization + metric residual + σ-weighting, not a new factor — but if the student avoided touching the DBA for a reason (build issues, CUDA kernel, fear of breaking the tracker), every downstream item slips and the plan must be re-cut. This question gates everything below.

## §3 New experiments (kill-gated, survivable order)

**E1 — metric-factor arm.** Wire the prior as a metric-depth residual: no per-keyframe median normalization, teacher depth in metres, per-pixel σ weighting. Three-arm comparison on the existing 10 sequences: stock (normalized) vs metric-factor-adopt vs trajectory-anchored. Expected: adopt arm inherits teacher bias (TUM ≈ 0.90, matching the draft's anchored-to-teacher numbers). **Value even if nothing else lands**: this single arm repairs the draft's biggest exposure — it separates the universal finding (gauge null direction) from the vehicle artifact (median normalization discards scale; §5.8 "no local lever" is stock-vehicle-only, contradicted in general by Scalix's per-frame scale variables), by experiment instead of by rewritten prose.

**E2 — σ ladder + NIS.** On the E1 metric-factor arm, three treatments: (i) hand-tuned constant σ; (ii) frozen model-confidence-as-σ (the PRISM/Scalix-style treatment, reproduced in-backend per the v5 fence strategy); (iii) innovation-adapted σ (Mehra-style covariance matching on the depth-prior channel). Report **NIS on the depth channel** (residual + σ only — cheap, the right statistic for the left side). Pose-space NEES needs gauge-fixed marginal covariances out of the DBA's reduced Schur system — real engineering; **budget as optional**, not load-bearing. Evaluate in-domain (TUM) AND under shift (EuRoC): the claim is that adaptation keeps the weighting consistent where frozen treatments go overconfident. **Pre-registered gate**: ladder flat (adapted ≤ frozen under shift) → drop C3, paper ships as audit + gate + protocol organized by §0's principle (weaker but submittable); ladder shows gain under shift → full paper.

**E3 — gate hardening (parallel, cheap).** (i) Expand n: add the remaining 6 EuRoC sequences (note: extra TUM sequences add only negatives and do not tighten the positive-side CI — the positives are what's scarce). (ii) **Blind-spot arm (advisor-flagged, mandatory)**: the gate detects teacher *inconsistency* across views, not teacher *bias* — a teacher consistently 20% off has low dispersion, passes the gate, and the anchored result is 20% off (TUM already shows this: gate passes, adopted scale 0.907 ≈ teacher bias 0.903). MapAnything is K-conditionable → feed perturbed intrinsics to induce a *constant* scale bias, show the gate does NOT fire, and state that this is by construction. Reported as a designed limitation it's honest; found by a reviewer it kills the AUROC headline. (iii) Define the positive class precisely (scale error above which threshold makes a sequence "gate-positive"). (iv) One diagnostic for WHY MapAnything's dispersion carries signal while DA-V2's doesn't (hypothesis: multi-view consistency in the teacher; test it, don't just observe it) + per-model 1-hour gate-calibration recipe as protocol step 0 — turns "model-specific" from limitation into finding.

## §4 Framing fixes to existing content (no new compute)

1. **Universal/vehicle split** rewritten through §3.3, §5.8 and the conclusion (E1 provides the evidence). The conclusion's "not a cleverer bias or covariance estimator" holds for the global direction only — restrict it.
2. **Headline reframe**: 5.9m→0.11m is catastrophe prevention on gate-flagged sequences, not a mean-ATE improvement; the baseline (teacher-scale-only everywhere) must be named as the naive default, and the protocol's cost stated: 11–27 sparse anchor pairs, one-shot, vs continuous RGB-D sensing. Build the "if you have RGB-D anyway, why mono?" answer into §1 of the paper.
3. **Positioning paragraph** (currently missing; Related Work just lists neighbors): PRISM/Scalix/DropD all achieve metric mono by *adopting* the teacher's scale and work because their teachers are in-domain; none can detect when adoption fails. The trust gate is their missing failure detector; the NIS accounting is their missing consistency evidence.
4. **Teacher-bias vs adopted-scale table**: the ~9% TUM adopted error vs PRISM's claimed 3.3% is teacher bias faithfully inherited, not method inferiority — table teacher-vs-GT bias next to adopted-scale error per sequence so the reviewer draws the conclusion we want.
5. **Proposition, not theorem**: one paragraph formalizing the null direction; the *corollary* (any estimator state aligned with the null direction is unidentifiable — hence bias-states-in-mono are structurally empty) is the point. A theorem environment around a textbook fact reads as overselling.

## §5 Hard blockers (before any submission)

- **Merrill IJRR 2025 library check** (10.1177/02783649241262452): the bib currently contains a GUESSED title inherited from our action item. If the journal extension formalizes learned-depth scale observability, §C1 must be re-scoped. Mitigating: Merrill's line is visual-inertial (IMU makes scale observable — different setting), but verify.
- **Reference pass**: every "TODO: confirm" entry resolved against arXiv/DBLP. Non-negotiable.
- **Codex GPT-5.5 xhigh cross-review** of the revised draft + the pending NOVELTY_CHECK_V5 re-verify (quota returned Sep 15).

## §6 Timeline

| item | Student | Desk (us) |
|---|---|---|
| 0 (now) | answer §2 question | Merrill check; reference pass; Codex review of current draft |
| 1 | E1 metric-factor arm | proposition + corollary text; positioning paragraph |
| 2 | E2 σ ladder + NIS | E3(iii)/(iv) definitions; teacher-bias table from existing logs |
| 3 | E3(i)/(ii) gate expansion + K-perturbation | framing fixes §4 merged into draft |
| 4 | buffer / pose-NEES if cheap | full-paper Codex review; venue decision |

## §7 Kill gates & fallbacks

- **E2 flat** → audit + gate + protocol paper (principle-organized); venue drops half a tier but survives.
- **E1 blocked** (student cannot touch the DBA) → prose-only universal/vehicle split + all §4 fixes + E3; paper stays study-tier; escalate the fork back to Qing.
- **Merrill preempts** → identifiability re-scoped to "system-level consequences + audit protocol," gate/anchor/ladder unaffected.
- **Gate blind-spot arm embarrasses the AUROC** (fires on constant bias, or misses more than designed) → report as measured boundary; the gate claim narrows to inconsistency detection — still the only failure detector in the neighbor set.

## §8 Venue

RA-L
