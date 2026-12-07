# OPSD: method proposal (draft framing)

Main story: **A > OPSD > B**. TacitTouch is positioned in related work, not as the main comparison.

## Problem

Tactile sensing makes contact-rich manipulation more reliable, but many deployment settings have no tactile sensors, or they are fragile or costly to maintain. We ask: *given a visuotactile policy that already solves a task, how cheaply can we obtain a vision-only policy that keeps as much of the tactile benefit as possible?*

## Observation

Simply removing touch from a visuotactile policy fails. On grasp_chip, our visuotactile policy A succeeds in 35/50 episodes with touch, but in 0/29 when its tactile tokens are masked. Its knowledge of the task is still in the weights, yet the policy has never acted without touch, so the denoising trajectories it produces without touch drift into states it never learned to handle. A vision-only policy trained from scratch on the same demonstrations (B) reaches 14/50.

## Method: On-Policy Self-Distillation (OPSD)

We initialize the student *from the teacher itself*, with its tactile input masked, and train it to match the frozen teacher's velocity field at points along the student's own denoising trajectory. At each step we sample noise, roll out the student's K-step Euler sampler without gradient, pick one intermediate point (x_q, t_q), and minimize

    || v_student(x_q, t_q | vision) - v_teacher(x_q, t_q | vision, touch) ||^2

The teacher is queried exactly where the student goes, so supervision covers the states the deployed student will actually visit. The loss has a single velocity-matching term, with no demonstration loss, no feature matching and no auxiliary heads. Because the student starts from the teacher, it only has to learn to act without touch, not the task itself: training takes 5k steps, compared with 20k for training a policy from scratch.

## Claim

Under the same demonstrations and architecture family, A > OPSD > B: OPSD recovers a substantial part of the tactile benefit while using only vision at inference. On grasp_chip, OPSD reaches 26/50, against 14/50 for B (exact McNemar test on paired seeds, p = 0.029). We do not claim to be the first to distill touch into vision. Our contribution is that recovering it takes only a short self-distillation that starts from the teacher's own weights and uses one loss term.

## Controls that isolate the claim

1. **Touch, not extra training:** apply the identical OPSD procedure with B as its own teacher (B->B, also 5k steps). Any gain over B that B->B does not also reach can only come from touch.
2. **Naive removal:** A with touch masked, with no training (0/29), shows that the recovery comes from the distillation, not from the initialization.
3. **Generality:** the same ordering on at least 2-3 tasks, all evaluated on fixed paired seeds.
4. **Cost:** report training steps and GPU-hours for A, B and OPSD.

## Related work: TacitTouch

TacitTouch (arXiv 2611.28697) also distills a visuotactile pi0.5 teacher into a vision-only student. It trains the student from the base model for 20k steps with three losses: velocity matching, intermediate feature matching and demonstration supervision. OPSD differs in initialization (from the teacher, so it is self-distillation), objective (velocity matching only) and budget (5k steps). On tasks where TacitTouch reports no gain over vision-only (e.g. Insert Hole: 25 -> 25, teacher 85), OPSD tests whether starting from the teacher's own representation helps.

## Writing cautions

- "On-policy" alone is not a difference from TacitTouch: it also queries points on the student's own Euler trajectory.
- gc OPSD 1k (23/50) vs 5k (26/50) is not significant (p = 0.66). Do not write that 1k is as good as 5k.
