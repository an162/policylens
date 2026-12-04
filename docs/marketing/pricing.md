# Pricing sketch — PLAN ONLY

> **Status: plan, not an offer.** Nothing on this page exists or is for sale. PolicyLens
> today is the Apache-2.0 library in this repository, free for any use. This sketch is
> here to make the open-core idea concrete and to test it in conversations.

## Principle

The open-source library stays complete: everything needed to record, analyse, explain
and report on a policy on your own machine is and remains free. Paid tiers would sell
**convenience, collaboration and assurance** around it, not core features.

## Tiers (draft)

| | **Open source** | **Team** (planned) | **Assurance** (planned) |
|---|---|---|---|
| Price idea | Free, Apache-2.0 | ~€25–40 per user / month | Annual contract, quote-based |
| Who | Researchers, students, individual engineers | Research groups, small ML teams | Robotics / driving / industrial companies with review obligations |
| Recording, SAEs, labels, attribution | ✓ | ✓ | ✓ |
| Offline dashboard + audit report | ✓ | ✓ | ✓ |
| Hosted dashboard (share a link instead of an HTML file) | — | ✓ | ✓ |
| Team workspace: compare policies and training runs side by side | — | ✓ | ✓ |
| Run history and concept drift between checkpoints | — | ✓ | ✓ |
| Compliance-grade report templates (versioned, signed, change log) | — | — | ✓ |
| Self-hosted / on-premise deployment | — | — | ✓ |
| Support and onboarding for custom environments | Community (GitHub issues) | Email | Dedicated |

Academic and non-profit groups: free Team tier (idea).

## Why this split

- **Researchers and students** need the method and the code; charging them would kill
  adoption and citations.
- **Teams** feel the pain of passing HTML files around and of comparing many runs;
  hosting and comparison are real work to build and run.
- **Assurance buyers** need artefacts that stand up in reviews (versioning, signatures,
  traceability) and often cannot send data to a cloud service.

## Open questions to validate before building anything

1. Do RL teams actually share interpretability results today, and how?
2. Which review processes (internal safety reviews, customer audits, certification)
   would accept an automatically generated report, and what must it contain?
3. Is per-seat pricing right, or per-project / per-analysed-policy?
4. What is the minimum a hosted version must do better than the free HTML file?

## Next steps (when there is demand)

- Talk to 10–15 RL / robotics practitioners using the outreach templates in
  `launch-drafts.md`; record answers to the questions above.
- Only then decide whether to build any paid tier.
