# OPSD: method proposal (draft framing)

Main story: **A > OPSD > B**. TacitTouch is positioned in related work, not as the main comparison.
Status markers: [have] = result we already have; [todo] = experiment or analysis still needed before the sentence can go in the paper.

## 1. Problem

Tactile sensing makes contact-rich manipulation more reliable, but many deployment settings have no tactile sensors, or they are fragile or costly to maintain. Touch is therefore *privileged information*: available when we collect data and train, missing when we deploy. We ask: *given a visuotactile policy that already solves a task, how cheaply can we obtain a vision-only policy that keeps as much of the tactile benefit as possible?*

## 2. Motivation

**(a) Removing touch breaks the policy, but the knowledge is still there.** On grasp_chip, the visuotactile policy A succeeds in 35/50 episodes with touch and 0/29 with its tactile tokens masked [have]. Yet one thousand steps of distillation bring the masked policy to 23/50 [have]. A failure that collapses completely and then recovers this fast is not missing knowledge; it is a policy that has never been asked to act without touch.

**(b) Training with touch shapes what the policy sees.** A's vision backbone was trained jointly with touch, so its visual features were optimized to predict actions in situations where touch was informative. The missing piece is a correction around contact, not a new policy. The student therefore should not start from scratch or from the generic base model; it should start from the teacher, whose representation is already the closest vision-capable model to the behavior we want. [todo: support with analyses 6.2-6.4]

**(c) A minimal edit preserves what touch was not needed for.** Most of a trajectory (approach, transport) is decided by vision; touch matters near contact. Starting from the teacher, distillation only has to change the policy where the masked teacher disagrees with the full teacher, and leaves the rest of the behavior in place. Training from scratch must relearn everything and inherits the full gap of B. [todo: 6.3]

**(d) Supervise where the student goes.** A diffusion or flow policy acts through a multi-step sampler; small velocity errors move the sample off the states seen during training and compound over the following steps, the same exposure-bias problem DAgger addresses for sequential decisions. We therefore query the teacher on the student's own denoising trajectory. (This principle is shared with prior work, including TacitTouch; we do not claim it as new.)

## 3. Method: On-Policy Self-Distillation (OPSD)

The student is initialized from the teacher, with its tactile input masked, and trained to match the frozen teacher's velocity field at points along the student's own denoising trajectory. At each step we sample noise, roll out the student's K-step Euler sampler without gradient, pick one intermediate point (x_q, t_q), and minimize

    || v_student(x_q, t_q | vision) - v_teacher(x_q, t_q | vision, touch) ||^2

One loss term: no demonstration loss, no feature matching, no auxiliary heads. Training takes 5k steps, compared with 20k for training a policy from scratch [have].

Interpretation: OPSD is learning with privileged information in the denoising space. The teacher sees the privileged modality, the student sees only what is available at deployment, both share architecture and initialization, and the student is corrected on its own on-policy states.

## 4. Claim

Under the same demonstrations and architecture family, A > OPSD > B. On grasp_chip, OPSD reaches 26/50 against 14/50 for B (exact McNemar test on paired seeds, p = 0.029) [have]. We do not claim to be the first to distill touch into vision. Our contribution: recovering the tactile benefit needs only a short self-distillation that starts from the teacher's own weights and uses one loss term, and starting from the teacher is what makes this possible.

## 5. Controls that isolate the claim

1. **Touch, not extra training:** the identical OPSD procedure with B as its own teacher (B->B, 5k steps). [todo]
2. **Naive removal:** A with touch masked and no training, 0/29. [have]
3. **Initialization matters (key ablation for motivation b):** OPSD with the student initialized from the base model or from B instead of from A, same loss and budget. [todo]
4. **Generality:** the same ordering on 2-3 tasks, fixed paired seeds. [todo: second and third task]
5. **Cost:** training steps and GPU-hours for A, B and OPSD. [have estimates; measure]

## 6. Analyses that back the motivation

1. *Recovery speed:* success vs OPSD steps (0, 1k, 5k). [have 0/29, 23/50, 26/50]
2. *Representation proximity:* similarity (e.g. CKA) of action-expert features between student and teacher, for OPSD vs B. Parameter distance from A after OPSD vs from base after training B. [todo]
3. *Where touch matters:* velocity discrepancy between masked A and A along demonstrations, per phase (approach, contact, transport). Expect it to concentrate at contact, and OPSD to reduce it there. [todo]
4. *Feature alignment comes for free:* OPSD has no feature loss; check whether its features end up closer to the teacher than a student trained from base with explicit feature matching. [todo]

## 7. Related work: TacitTouch

TacitTouch (arXiv 2611.28697) also distills a visuotactile pi0.5 teacher into a vision-only student. It trains from the base model for 20k steps with three losses: velocity matching, intermediate feature matching and demonstration supervision. OPSD differs in initialization (from the teacher, i.e. self-distillation), objective (velocity matching only) and budget (5k steps). On tasks where TacitTouch reports no gain over vision-only (Insert Hole: 25 -> 25, teacher 85), OPSD tests whether starting from the teacher's own representation helps.

## 8. Writing cautions

- "On-policy" alone is not a difference from TacitTouch: it also queries points on the student's own Euler trajectory.
- TacitTouch reports that, *in its setup*, initializing the student from the pretrained base beats initializing from task-trained or teacher weights. Our motivation (b) says the opposite for OPSD. Control 5.3 is required; without it a reviewer can cite their result against us. If our ablation agrees with theirs, drop (b) and (c).
- gc OPSD 1k (23/50) vs 5k (26/50) is not significant (p = 0.66). Do not write that 1k is as good as 5k.
- "Closest representation" and "minimal edit" are hypotheses until 6.2 and 6.3 are measured; phrase them as motivation, not as findings.
