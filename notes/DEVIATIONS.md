# Deviations from the pre-registration

Each entry says what changed, when (relative to seeing results), and why.

1. Qwen3-4B probe cut from 80 to 48 conversations (implicit views dropped). Decided while Qwen3-1.7B was still generating and before any 4B output existed. Reason: Qwen3-1.7B took about 45 minutes for its 640 conversations on CPU, against my estimate of 20, and the whole run was already over my compute budget. The 4B probe now only estimates the explicit-view effect, single-turn, one order per case.
