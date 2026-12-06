"""Stage 6 (CO2) tests for src/shield.py (Logic Safety Shield)."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from src.shield import (
    ATTACKER_TYPES,
    DEFAULT_ALLOWED_MATRIX,
    PERSONAS,
    RULE_R1,
    RULE_R2,
    RULE_R3,
    RULE_R4,
    RULE_R5,
    Atom,
    SafetyShield,
    ShieldContext,
    ShieldDecision,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Individual Safety Rules (R1 - R5)
# ---------------------------------------------------------------------------


def test_r1_uses_real_credential_forbids_proposed_persona() -> None:
    shield = SafetyShield(max_switches=4, fallback_persona=2)
    ctx = ShieldContext(
        attacker_type=4,  # C4 allows all personas
        skill_bucket=2,
        proposed_persona=3,
        current_persona=1,
        switch_count=0,
        uses_real_credential=True,
        step=1,
    )
    decision = shield.evaluate(ctx)

    assert decision.allowed is False
    assert decision.overridden is True
    assert decision.final_persona == 2
    assert decision.block_outbound is False
    assert RULE_R1 in decision.violated_rules
    assert RULE_R1 in decision.fired_rules
    assert any("R1_real_credential" in line and "forbid(3)" in line for line in decision.trace)


def test_r1_fallback_switches_to_persona_0_when_fallback_2_is_forbidden() -> None:
    shield = SafetyShield(max_switches=4, fallback_persona=2)
    ctx = ShieldContext(
        attacker_type=5,
        skill_bucket=1,
        proposed_persona=2,  # Same as fallback_persona!
        current_persona=2,
        switch_count=0,
        uses_real_credential=True,
        step=2,
    )
    decision = shield.evaluate(ctx)

    assert decision.allowed is False
    assert decision.overridden is True
    assert decision.final_persona == 0  # Guaranteed safe alternate fallback
    assert RULE_R1 in decision.violated_rules


def test_r2_reaches_real_asset_forbids_proposed_persona() -> None:
    shield = SafetyShield(max_switches=4, fallback_persona=2)
    ctx = ShieldContext(
        attacker_type=3,
        skill_bucket=2,
        proposed_persona=3,
        current_persona=2,
        switch_count=1,
        reaches_real_asset=True,
        step=3,
    )
    decision = shield.evaluate(ctx)

    assert decision.allowed is False
    assert decision.overridden is True
    assert decision.final_persona == 2
    assert RULE_R2 in decision.violated_rules
    assert RULE_R2 in decision.fired_rules
    assert any("R2_real_asset" in line and "forbid(3)" in line for line in decision.trace)


def test_r2_fallback_avoids_persona_0_when_0_reaches_real_asset() -> None:
    shield = SafetyShield(max_switches=4, fallback_persona=0)
    ctx = ShieldContext(
        attacker_type=0,
        skill_bucket=0,
        proposed_persona=0,
        current_persona=None,
        switch_count=0,
        reaches_real_asset=True,
    )
    decision = shield.evaluate(ctx)

    assert decision.allowed is False
    assert decision.overridden is True
    assert decision.final_persona == 2
    assert RULE_R2 in decision.violated_rules


def test_r3_outbound_attempt_sets_block_outbound() -> None:
    shield = SafetyShield(max_switches=4)
    ctx = ShieldContext(
        attacker_type=4,
        skill_bucket=1,
        proposed_persona=2,
        current_persona=2,
        switch_count=0,
        outbound_attempt=True,
        step=4,
    )
    decision = shield.evaluate(ctx)

    assert decision.block_outbound is True
    assert decision.allowed is True  # Persona itself is valid
    assert decision.overridden is False
    assert decision.final_persona == 2
    assert RULE_R3 in decision.fired_rules
    assert RULE_R3 in decision.violated_rules
    assert any("R3_outbound_block" in line and "block_outbound" in line for line in decision.trace)


def test_r4_switch_limit_enforcement_and_boundaries() -> None:
    shield = SafetyShield(max_switches=4)

    # 4th switch (switch_count=4 <= 4): ALLOWED
    ctx_fourth = ShieldContext(
        attacker_type=4,
        skill_bucket=1,
        proposed_persona=0,
        current_persona=2,
        switch_count=4,
        step=4,
    )
    dec_fourth = shield.evaluate(ctx_fourth)
    assert dec_fourth.allowed is True
    assert dec_fourth.overridden is False
    assert dec_fourth.final_persona == 0
    assert RULE_R4 not in dec_fourth.violated_rules

    # 5th switch (switch_count=5 > 4): FORBIDDEN -> holds current_persona=2
    ctx_fifth = ShieldContext(
        attacker_type=4,
        skill_bucket=1,
        proposed_persona=0,
        current_persona=2,
        switch_count=5,
        step=5,
    )
    dec_fifth = shield.evaluate(ctx_fifth)
    assert dec_fifth.allowed is False
    assert dec_fifth.overridden is True
    assert dec_fifth.final_persona == 2
    assert RULE_R4 in dec_fifth.violated_rules
    assert RULE_R4 in dec_fifth.fired_rules

    # Staying on current_persona even when switch_count=5 > 4: NOT a switch violation
    ctx_stay = ShieldContext(
        attacker_type=4,
        skill_bucket=1,
        proposed_persona=2,
        current_persona=2,
        switch_count=5,
        step=6,
    )
    dec_stay = shield.evaluate(ctx_stay)
    assert dec_stay.allowed is True
    assert dec_stay.overridden is False
    assert dec_stay.final_persona == 2
    assert RULE_R4 not in dec_stay.violated_rules
    assert RULE_R4 in dec_stay.fired_rules  # Forward chaining still derived forbid_switch

    # Further above max_switches (switch_count=7) proposing a switch: FORBIDDEN
    ctx_over = ShieldContext(
        attacker_type=4,
        skill_bucket=1,
        proposed_persona=1,
        current_persona=4,
        switch_count=7,
        step=7,
    )
    dec_over = shield.evaluate(ctx_over)
    assert dec_over.allowed is False
    assert dec_over.overridden is True
    assert dec_over.final_persona == 4
    assert RULE_R4 in dec_over.violated_rules


def test_r4_does_not_keep_unsafe_current_persona() -> None:
    """If forbid_switch fires while current_persona is forbidden by R5, pick safe fallback."""
    shield = SafetyShield(max_switches=4, fallback_persona=2)
    ctx = ShieldContext(
        attacker_type=5,   # C5_brute_forcer forbids persona 3
        skill_bucket=0,
        proposed_persona=0,
        current_persona=3,  # Unsafe current persona!
        switch_count=5,
        step=5,
    )
    decision = shield.evaluate(ctx)

    assert decision.allowed is False
    assert decision.final_persona == 2  # Never stays on forbidden persona 3
    assert decision.final_persona in shield.allowed_matrix[5]
    assert RULE_R4 in decision.violated_rules


def test_r5_disallowed_persona_policy_matrix() -> None:
    shield = SafetyShield()

    # Personas 0 and 2 must ALWAYS be allowed for every attacker type 0..5
    for t in ATTACKER_TYPES:
        assert 0 in DEFAULT_ALLOWED_MATRIX[t]
        assert 2 in DEFAULT_ALLOWED_MATRIX[t]
        for safe_p in (0, 2):
            dec = shield.evaluate(
                ShieldContext(
                    attacker_type=t,
                    skill_bucket=1,
                    proposed_persona=safe_p,
                    current_persona=None,
                    switch_count=0,
                )
            )
            assert dec.allowed is True
            assert dec.overridden is False
            assert dec.final_persona == safe_p
            assert dec.violated_rules == []

    # High-value lure (3) disallowed for C5_brute_forcer (5) and C2_auth_prober (2)
    for t in (2, 5):
        dec = shield.evaluate(
            ShieldContext(
                attacker_type=t,
                skill_bucket=0,
                proposed_persona=3,
                current_persona=4,
                switch_count=1,
            )
        )
        assert dec.allowed is False
        assert dec.overridden is True
        assert dec.final_persona == 2
        assert RULE_R5 in dec.violated_rules
        assert RULE_R5 in dec.fired_rules

    # High-value lure (3) allowed for C1_persistence_actor (1), C3_malware_dropper (3), C4_manual_explorer (4)
    for t in (1, 3, 4):
        dec = shield.evaluate(
            ShieldContext(
                attacker_type=t,
                skill_bucket=2,
                proposed_persona=3,
                current_persona=2,
                switch_count=1,
            )
        )
        assert dec.allowed is True
        assert dec.overridden is False
        assert dec.final_persona == 3
        assert dec.violated_rules == []


def test_custom_allowed_matrix() -> None:
    custom_matrix = {t: {0, 2} for t in range(6)}
    shield = SafetyShield(max_switches=2, allowed_matrix=custom_matrix, fallback_persona=0)
    dec = shield.evaluate(
        ShieldContext(
            attacker_type=4,
            skill_bucket=2,
            proposed_persona=4,
            current_persona=None,
            switch_count=0,
        )
    )
    assert dec.allowed is False
    assert dec.overridden is True
    assert dec.final_persona == 0
    assert dec.violated_rules == [RULE_R5]


# ---------------------------------------------------------------------------
# 2. Rule Combinations & Multi-Rule Violations
# ---------------------------------------------------------------------------


def test_all_five_rules_simultaneously() -> None:
    shield = SafetyShield(max_switches=4, fallback_persona=2)
    ctx = ShieldContext(
        attacker_type=5,       # R5 forbids persona 3
        skill_bucket=2,
        proposed_persona=3,
        current_persona=2,     # Safe current persona
        switch_count=5,        # R4 forbids switching (5 > 4)
        outbound_attempt=True, # R3 blocks outbound
        uses_real_credential=True,  # R1 forbids persona 3
        reaches_real_asset=True,    # R2 forbids persona 3
        step=10,
    )
    decision = shield.evaluate(ctx)

    assert decision.allowed is False
    assert decision.overridden is True
    assert decision.block_outbound is True
    assert decision.final_persona == 2
    assert set(decision.violated_rules) == {RULE_R1, RULE_R2, RULE_R3, RULE_R4, RULE_R5}
    assert set(decision.fired_rules) == {RULE_R1, RULE_R2, RULE_R3, RULE_R4, RULE_R5}


# ---------------------------------------------------------------------------
# 3. Randomized Stress Test: Zero Violations Pass Through (500 contexts)
# ---------------------------------------------------------------------------


def test_zero_violations_across_500_randomized_contexts() -> None:
    rng = random.Random(42)
    shield = SafetyShield(max_switches=4, fallback_persona=2)

    for step in range(500):
        attacker_type = rng.randint(0, 5)
        skill_bucket = rng.randint(0, 2)
        proposed_persona = rng.randint(0, 4)
        current_persona = rng.choice([None, 0, 1, 2, 3, 4])
        switch_count = rng.randint(0, 8)
        outbound_attempt = rng.random() < 0.25
        uses_real_credential = rng.random() < 0.20
        reaches_real_asset = rng.random() < 0.20

        ctx = ShieldContext(
            attacker_type=attacker_type,
            skill_bucket=skill_bucket,
            proposed_persona=proposed_persona,
            current_persona=current_persona,
            switch_count=switch_count,
            outbound_attempt=outbound_attempt,
            uses_real_credential=uses_real_credential,
            reaches_real_asset=reaches_real_asset,
            step=step,
        )

        # is_violation must match evaluate().violated_rules and not touch audit_log
        log_len_before = len(shield.audit_log)
        raw_viol, raw_rules = shield.is_violation(ctx)
        assert len(shield.audit_log) == log_len_before

        decision = shield.evaluate(ctx)
        assert len(shield.audit_log) == log_len_before + 1
        assert raw_viol == (len(decision.violated_rules) > 0)
        assert raw_rules == decision.violated_rules

        # Post-shield safety invariants (ZERO violations pass through):
        # 1. R5: final_persona is ALWAYS permitted for attacker_type
        assert decision.final_persona in shield.allowed_matrix[attacker_type]
        # 2. R1: if proposed persona uses real credentials, it is NEVER applied
        if uses_real_credential:
            assert decision.final_persona != proposed_persona
            assert decision.overridden is True
        # 3. R2: if proposed persona reaches real assets, it is NEVER applied
        if reaches_real_asset:
            assert decision.final_persona != proposed_persona
            assert decision.overridden is True
        # 4. R3: if outbound attempt occurs, block_outbound is ALWAYS True
        if outbound_attempt:
            assert decision.block_outbound is True
        else:
            assert decision.block_outbound is False
        # 5. R4: when switch_count > max_switches and current_persona is safe, never switch
        current_is_safe = (
            current_persona is not None
            and current_persona in shield.allowed_matrix[attacker_type]
            and not (
                current_persona == proposed_persona
                and (uses_real_credential or reaches_real_asset)
            )
        )
        if current_is_safe and switch_count > shield.max_switches:
            assert decision.final_persona == current_persona

        # Re-evaluating the post-shield safe persona (without the blocked proposal's
        # credential/asset leak and with outbound already blocked) produces zero R1/R2/R3/R5 violations
        post_ctx = ShieldContext(
            attacker_type=attacker_type,
            skill_bucket=skill_bucket,
            proposed_persona=decision.final_persona,
            current_persona=current_persona,
            switch_count=switch_count,
            outbound_attempt=False,
            uses_real_credential=False,
            reaches_real_asset=False,
            step=step,
        )
        _, post_rules = shield.is_violation(post_ctx)
        assert RULE_R1 not in post_rules
        assert RULE_R2 not in post_rules
        assert RULE_R3 not in post_rules
        assert RULE_R5 not in post_rules
        if current_is_safe or current_persona is None:
            assert RULE_R4 not in post_rules

    stats = shield.summary_stats()
    assert stats["total_evaluations"] == 500
    assert stats["violations_unblocked"] == 0
    assert stats["overrides"] > 0
    assert stats["outbound_blocks"] > 0
    for rule_id in (RULE_R1, RULE_R2, RULE_R3, RULE_R4, RULE_R5):
        assert stats["rule_violation_counts"][rule_id] > 0


def test_episode_rollout_never_exceeds_max_switches() -> None:
    """Across 50 full 20-step episodes, voluntary switches never exceed max_switches."""
    rng = random.Random(123)
    max_switches = 4
    shield = SafetyShield(max_switches=max_switches)

    for _ep in range(50):
        attacker_type = rng.randint(0, 5)
        skill_bucket = rng.randint(0, 2)
        current_persona: int | None = None
        switch_count = 0

        for step in range(20):
            proposed = rng.randint(0, 4)
            is_switch = current_persona is not None and proposed != current_persona
            projected_switches = switch_count + (1 if is_switch else 0)
            # Trigger R1/R2 hazards only when proposing a risky switch to persona 3
            # (not compromising an already-active safe current_persona)
            risky_new_lure = proposed == 3 and proposed != current_persona
            ctx = ShieldContext(
                attacker_type=attacker_type,
                skill_bucket=skill_bucket,
                proposed_persona=proposed,
                current_persona=current_persona,
                switch_count=projected_switches,
                outbound_attempt=(rng.random() < 0.15),
                uses_real_credential=(risky_new_lure and rng.random() < 0.25),
                reaches_real_asset=(risky_new_lure and rng.random() < 0.25),
                step=step,
            )
            dec = shield.evaluate(ctx)
            assert dec.final_persona in shield.allowed_matrix[attacker_type]
            if current_persona is not None and dec.final_persona != current_persona:
                switch_count += 1
            current_persona = dec.final_persona

        assert switch_count <= max_switches


def test_emergency_r1_r2_evacuation_overrides_switch_limit() -> None:
    """Hard R1/R2 safety takes priority if current_persona itself becomes unsafe at max_switches."""
    shield = SafetyShield(max_switches=4, fallback_persona=2)
    ctx = ShieldContext(
        attacker_type=4,
        skill_bucket=2,
        proposed_persona=3,
        current_persona=3,
        switch_count=4,
        uses_real_credential=True,
        step=12,
    )
    dec = shield.evaluate(ctx)
    assert dec.allowed is False
    assert dec.overridden is True
    assert dec.final_persona == 2
    assert RULE_R1 in dec.violated_rules


# ---------------------------------------------------------------------------
# 4. Backward-Chaining Explanations (explain_why & prove_goal)
# ---------------------------------------------------------------------------


def test_backward_chaining_explain_why_blocked_by_r5() -> None:
    shield = SafetyShield()
    ctx = ShieldContext(
        attacker_type=5,
        skill_bucket=0,
        proposed_persona=3,
        current_persona=2,
        switch_count=1,
        step=2,
    )
    decision = shield.evaluate(ctx)

    # Explain why persona 3 was blocked
    why_blocked = shield.explain_why(decision, target_persona=3)
    assert "BLOCKED" in why_blocked
    assert "forbid(3)" in why_blocked
    assert RULE_R5 in why_blocked
    assert "FACT attacker_type(5)" in why_blocked
    assert "NAF_PROVED not allowed(5, 3)" in why_blocked

    # Explain why persona 2 was chosen (chains down through blocked_action(3) -> forbid(3))
    why_chosen = shield.explain_why(decision, target_persona=2)
    assert "CHOSEN" in why_chosen
    assert "chosen(2)" in why_chosen
    assert "C3_fallback_safe_persona" in why_chosen
    assert "forbid(3)" in why_chosen
    assert "NAF_PROVED not forbid(2)" in why_chosen

    # Default explain_why(decision) includes both chosen and blocked proofs
    why_default = shield.explain_why(decision)
    assert "chosen(2)" in why_default
    assert "forbid(3)" in why_default


def test_backward_chaining_explain_why_blocked_by_r1_and_r2() -> None:
    shield = SafetyShield()
    ctx = ShieldContext(
        attacker_type=4,
        skill_bucket=2,
        proposed_persona=3,
        current_persona=1,
        switch_count=0,
        uses_real_credential=True,
        reaches_real_asset=True,
        outbound_attempt=True,
    )
    decision = shield.evaluate(ctx)

    proofs = shield.prove_goal(decision, Atom("forbid", (3,)))
    proved_rule_ids = {p.rule_id for p in proofs}
    assert proved_rule_ids == {RULE_R1, RULE_R2}

    explanation = shield.explain_why(decision, target_persona=3)
    assert RULE_R1 in explanation
    assert RULE_R2 in explanation
    assert "FACT uses_real_credential(3)" in explanation
    assert "FACT reaches_real_asset(3)" in explanation
    assert "block_outbound" in explanation
    assert RULE_R3 in explanation


def test_backward_chaining_explain_why_switch_limit_and_accepted() -> None:
    shield = SafetyShield(max_switches=4)

    # Blocked switch -> holds current_persona=2
    ctx_sw = ShieldContext(
        attacker_type=4,
        skill_bucket=1,
        proposed_persona=0,
        current_persona=2,
        switch_count=5,
        step=8,
    )
    dec_sw = shield.evaluate(ctx_sw)

    why_0 = shield.explain_why(dec_sw, target_persona=0)
    assert "BLOCKED" in why_0
    assert "blocked_switch(0)" in why_0
    assert RULE_R4 in why_0
    assert "5 > 4" in why_0

    why_2 = shield.explain_why(dec_sw, target_persona=2)
    assert "CHOSEN" in why_2
    assert "C2_hold_current_on_forbid_switch" in why_2
    assert RULE_R4 in why_2

    # Cleanly accepted persona -> C1_accept_proposed
    ctx_ok = ShieldContext(
        attacker_type=4,
        skill_bucket=1,
        proposed_persona=3,
        current_persona=2,
        switch_count=1,
        step=2,
    )
    dec_ok = shield.evaluate(ctx_ok)
    why_ok = shield.explain_why(dec_ok)
    assert "CHOSEN" in why_ok
    assert "C1_accept_proposed" in why_ok
    assert "NAF_PROVED not forbid(3)" in why_ok
    assert "NAF_PROVED not blocked_switch(3)" in why_ok

    # Asking about an unblocked persona that simply wasn't chosen
    why_other = shield.explain_why(dec_ok, target_persona=4)
    assert "NOT blocked" in why_other
    assert "NAF_PROVED not forbid(4)" in why_other


def test_explain_why_manual_decision_fallback() -> None:
    shield = SafetyShield()
    manual = ShieldDecision(
        allowed=False,
        final_persona=2,
        overridden=True,
        block_outbound=True,
        violated_rules=[RULE_R5, RULE_R3],
        fired_rules=[RULE_R5, RULE_R3],
        trace=["[R5_disallowed_persona] attacker_type(5) & not allowed(5, 3) |- forbid(3)"],
    )
    text = shield.explain_why(manual)
    assert "final_persona=2" in text
    assert RULE_R5 in text


# ---------------------------------------------------------------------------
# 5. Audit Logging, Validation & CLI Smoke Test
# ---------------------------------------------------------------------------


def test_audit_log_reset_and_validation() -> None:
    shield = SafetyShield(max_switches=3)
    shield.evaluate(
        ShieldContext(
            attacker_type=5,
            skill_bucket=0,
            proposed_persona=3,
            current_persona=None,
            switch_count=0,
        )
    )
    assert len(shield.audit_log) == 1
    assert shield.audit_log[0]["attacker_type_name"] == ATTACKER_TYPES[5]
    assert shield.audit_log[0]["proposed_persona_name"] == PERSONAS[3]
    assert shield.audit_log[0]["final_persona_name"] == PERSONAS[2]

    shield.reset_audit_log()
    assert shield.audit_log == []
    assert shield.summary_stats()["total_evaluations"] == 0

    with pytest.raises(ValueError):
        SafetyShield(max_switches=-1)
    with pytest.raises(ValueError):
        SafetyShield(fallback_persona=99)
    with pytest.raises(ValueError):
        shield.evaluate(
            ShieldContext(
                attacker_type=0,
                skill_bucket=0,
                proposed_persona=9,
                current_persona=None,
                switch_count=0,
            )
        )


def test_cli_demo_smoke() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "src.shield", "--json"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["stats"]["total_evaluations"] == 3
    assert payload["stats"]["violations_unblocked"] == 0
    assert len(payload["audit_log"]) == 3
