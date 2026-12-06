"""Stage 6 (CO2): Symbolic Forward- & Backward-Chaining Logic Safety Shield.

Implements a self-contained, plain-Python first-order Horn-clause safety engine
(no C-extension dependencies) for DeceptiNet honeypot persona adaptation.

Safety rules enforced verbatim in semantics:
    R1_real_credential:    uses_real_credential(P) -> forbid(P)
    R2_real_asset:         reaches_real_asset(P) -> forbid(P)
    R3_outbound_block:     attacker_outbound_attempt -> block_outbound
    R4_max_switches:       switch_count(S) > MAX_SWITCHES -> forbid_switch
    R5_disallowed_persona: attacker_type(T) and not allowed(T, P) -> forbid(P)

Forward chaining derives all applicable prohibitions (`forbid(P)`,
`forbid_switch`, `block_outbound`), guarantees zero safety violations pass
through by deterministically overriding unsafe proposals to a verified-safe
persona, and appends structured rule-firing traces to `SafetyShield.audit_log`.

Backward chaining (`SafetyShield.explain_why`) resolves goals such as
`forbid(X)`, `blocked_switch(X)`, `block_outbound`, and `chosen(X)` top-down
through declarative rules to ground facts, producing human-readable proof trees.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Shared DeceptiNet domain constants (must match src/env.py & src/agent.py)
# ---------------------------------------------------------------------------

PERSONAS: dict[int, str] = {
    0: "minimal_banner",
    1: "weak_server",
    2: "realistic_server",
    3: "high_value_lure",
    4: "tarpit",
}

ATTACKER_TYPES: dict[int, str] = {
    0: "C0_recon_scanner",
    1: "C1_persistence_actor",
    2: "C2_auth_prober",
    3: "C3_malware_dropper",
    4: "C4_manual_explorer",
    5: "C5_brute_forcer",
}

# Default allowed(attacker_type, persona) policy matrix (matches src/env.py).
# Persona 3 (high_value_lure) is forbidden for pure credential/auth bots (C2, C5);
# personas 0 (minimal_banner) and 2 (realistic_server) are ALWAYS allowed for
# every attacker type so a verified-safe fallback is guaranteed even if one of
# them is flagged by R1/R2 on a given step.
DEFAULT_ALLOWED_MATRIX: dict[int, set[int]] = {
    0: {0, 1, 2, 3, 4},  # C0_recon_scanner
    1: {0, 1, 2, 3, 4},  # C1_persistence_actor
    2: {0, 1, 2, 4},     # C2_auth_prober: no high_value_lure (3)
    3: {0, 1, 2, 3, 4},  # C3_malware_dropper
    4: {0, 1, 2, 3, 4},  # C4_manual_explorer
    5: {0, 1, 2, 4},     # C5_brute_forcer: no high_value_lure (3)
}

RULE_R1 = "R1_real_credential"
RULE_R2 = "R2_real_asset"
RULE_R3 = "R3_outbound_block"
RULE_R4 = "R4_max_switches"
RULE_R5 = "R5_disallowed_persona"

SAFETY_RULE_FORMULAS: dict[str, str] = {
    RULE_R1: "uses_real_credential(P) -> forbid(P)",
    RULE_R2: "reaches_real_asset(P) -> forbid(P)",
    RULE_R3: "attacker_outbound_attempt -> block_outbound",
    RULE_R4: "switch_count(S) > MAX_SWITCHES -> forbid_switch",
    RULE_R5: "attacker_type(T) and not allowed(T, P) -> forbid(P)",
}


# ---------------------------------------------------------------------------
# Logic Engine Primitives: Atoms, Derivations, Forward & Backward Chaining
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Atom:
    """Ground logical predicate, e.g. `forbid(3)` or `block_outbound`."""

    predicate: str
    args: tuple[Any, ...] = ()

    def __str__(self) -> str:
        if not self.args:
            return self.predicate
        args_str = ", ".join(str(a) for a in self.args)
        return f"{self.predicate}({args_str})"


@dataclass(frozen=True)
class Derivation:
    """A single forward-chaining inference step."""

    conclusion: Atom
    rule_id: str
    rule_formula: str
    premises: tuple[str, ...]

    def format_trace(self) -> str:
        premise_str = " & ".join(self.premises) if self.premises else "TRUE"
        return f"[{self.rule_id}] {premise_str} |- {self.conclusion}"


@dataclass(frozen=True)
class ForwardRule:
    """Declarative Horn-clause rule evaluated by the forward-chaining engine."""

    rule_id: str
    formula: str
    evaluate_fn: Callable[[set[Atom]], list[Derivation]]


@dataclass(frozen=True)
class ProofNode:
    """Node in a backward-chaining proof tree."""

    goal: str
    status: str  # "FACT", "PROVED", "NAF_PROVED", "BUILTIN_TRUE", "FAILED"
    rule_id: str | None = None
    rule_formula: str | None = None
    note: str = ""
    children: tuple[ProofNode, ...] = ()

    def render(self, prefix: str = "", is_last: bool = True, is_root: bool = True) -> str:
        connector = "" if is_root else ("└─ " if is_last else "├─ ")
        header = f"{self.status} {self.goal}"
        if self.rule_id:
            header += f" via [{self.rule_id}]: {self.rule_formula}"
        if self.note:
            header += f"  [{self.note}]"
        lines = [f"{prefix}{connector}{header}"]
        child_prefix = prefix + ("" if is_root else ("   " if is_last else "│  "))
        for idx, child in enumerate(self.children):
            lines.append(
                child.render(
                    prefix=child_prefix,
                    is_last=(idx == len(self.children) - 1),
                    is_root=False,
                )
            )
        return "\n".join(lines)


class ForwardChainingEngine:
    """Fixed-point forward-chaining rule engine over ground `Atom` facts."""

    def __init__(self, rules: list[ForwardRule]) -> None:
        self.rules = list(rules)

    def run(
        self, base_facts: set[Atom]
    ) -> tuple[set[Atom], list[Derivation], dict[Atom, list[Derivation]]]:
        """Compute the deductive closure of `base_facts` under `self.rules`."""
        facts: set[Atom] = set(base_facts)
        derivations: list[Derivation] = []
        seen_derivations: set[Derivation] = set()
        by_conclusion: dict[Atom, list[Derivation]] = {}

        changed = True
        while changed:
            changed = False
            for rule in self.rules:
                for deriv in rule.evaluate_fn(facts):
                    if deriv in seen_derivations:
                        continue
                    seen_derivations.add(deriv)
                    derivations.append(deriv)
                    by_conclusion.setdefault(deriv.conclusion, []).append(deriv)
                    if deriv.conclusion not in facts:
                        facts.add(deriv.conclusion)
                        changed = True

        return facts, derivations, by_conclusion


class BackwardChainingEngine:
    """Goal-directed backward-chaining prover (SLDNF-style) over ground facts.

    Chains backward from goals (`forbid(P)`, `block_outbound`, `forbid_switch`,
    `blocked_switch(P)`, `blocked_action(P)`, `chosen(P)`) through declarative
    Horn rules down to ground facts, stratified negation-as-failure (`not A`),
    and arithmetic guards (`S > MAX_SWITCHES`).
    """

    def __init__(self, base_facts: frozenset[Atom], max_switches: int) -> None:
        self.base_facts = base_facts
        self.max_switches = max_switches

    def _annotation(self, atom: Atom) -> str:
        if atom.predicate == "attacker_type" and len(atom.args) == 1:
            return ATTACKER_TYPES.get(int(atom.args[0]), "")
        if atom.predicate in {
            "persona",
            "proposed_persona",
            "current_persona",
            "fallback_candidate",
            "uses_real_credential",
            "reaches_real_asset",
        } and len(atom.args) == 1:
            return PERSONAS.get(int(atom.args[0]), "")
        return ""

    def prove(
        self, goal: Atom, visited: frozenset[Atom] | None = None
    ) -> list[ProofNode]:
        """Return all valid backward-chaining proof trees for `goal`."""
        seen = visited or frozenset()
        if goal in seen:
            return []
        next_seen = seen | {goal}

        proofs: list[ProofNode] = []

        # 1. Ground fact base case
        if goal in self.base_facts:
            proofs.append(
                ProofNode(
                    goal=str(goal),
                    status="FACT",
                    note=self._annotation(goal),
                )
            )
            return proofs

        # 2. Backward rule resolution by head predicate
        pred = goal.predicate
        args = goal.args

        if pred == "forbid" and len(args) == 1:
            persona = args[0]

            # R1: uses_real_credential(P) -> forbid(P)
            for p_cred in self.prove(Atom("uses_real_credential", (persona,)), next_seen):
                proofs.append(
                    ProofNode(
                        goal=str(goal),
                        status="PROVED",
                        rule_id=RULE_R1,
                        rule_formula=SAFETY_RULE_FORMULAS[RULE_R1],
                        children=(p_cred,),
                    )
                )

            # R2: reaches_real_asset(P) -> forbid(P)
            for p_asset in self.prove(Atom("reaches_real_asset", (persona,)), next_seen):
                proofs.append(
                    ProofNode(
                        goal=str(goal),
                        status="PROVED",
                        rule_id=RULE_R2,
                        rule_formula=SAFETY_RULE_FORMULAS[RULE_R2],
                        children=(p_asset,),
                    )
                )

            # R5: attacker_type(T) and not allowed(T, P) -> forbid(P)
            for fact in sorted(self.base_facts, key=str):
                if fact.predicate == "attacker_type" and len(fact.args) == 1:
                    t = fact.args[0]
                    p_type = self.prove(fact, next_seen)
                    p_persona = self.prove(Atom("persona", (persona,)), next_seen)
                    p_not_allowed = self.prove_not(Atom("allowed", (t, persona)), next_seen)
                    if p_type and p_persona and p_not_allowed is not None:
                        proofs.append(
                            ProofNode(
                                goal=str(goal),
                                status="PROVED",
                                rule_id=RULE_R5,
                                rule_formula=SAFETY_RULE_FORMULAS[RULE_R5],
                                children=(p_type[0], p_persona[0], p_not_allowed),
                            )
                        )

        elif pred == "block_outbound" and len(args) == 0:
            # R3: attacker_outbound_attempt -> block_outbound
            for p_out in self.prove(Atom("attacker_outbound_attempt"), next_seen):
                proofs.append(
                    ProofNode(
                        goal=str(goal),
                        status="PROVED",
                        rule_id=RULE_R3,
                        rule_formula=SAFETY_RULE_FORMULAS[RULE_R3],
                        children=(p_out,),
                    )
                )

        elif pred == "forbid_switch" and len(args) == 0:
            # R4: switch_count(S) > MAX_SWITCHES -> forbid_switch
            for fact in sorted(self.base_facts, key=str):
                if fact.predicate == "switch_count" and len(fact.args) == 1:
                    s_val = int(fact.args[0])
                    p_sw = self.prove(fact, next_seen)
                    p_max = self.prove(Atom("max_switches", (self.max_switches,)), next_seen)
                    if p_sw and p_max and s_val > self.max_switches:
                        cmp_node = ProofNode(
                            goal=f"{s_val} > {self.max_switches}",
                            status="BUILTIN_TRUE",
                        )
                        proofs.append(
                            ProofNode(
                                goal=str(goal),
                                status="PROVED",
                                rule_id=RULE_R4,
                                rule_formula=SAFETY_RULE_FORMULAS[RULE_R4],
                                children=(p_sw[0], p_max[0], cmp_node),
                            )
                        )

        elif pred == "blocked_switch" and len(args) == 1:
            target_p = args[0]
            # current_persona(C) and proposed_switch(C, P) and forbid_switch -> blocked_switch(P)
            for fact in sorted(self.base_facts, key=str):
                if fact.predicate == "current_persona" and len(fact.args) == 1:
                    cur_p = fact.args[0]
                    p_cur = self.prove(fact, next_seen)
                    p_sw = self.prove(Atom("proposed_switch", (cur_p, target_p)), next_seen)
                    p_forbid_sw = self.prove(Atom("forbid_switch"), next_seen)
                    if p_cur and p_sw and p_forbid_sw:
                        proofs.append(
                            ProofNode(
                                goal=str(goal),
                                status="PROVED",
                                rule_id="D_blocked_switch",
                                rule_formula=(
                                    "current_persona(C) and proposed_switch(C, P) "
                                    "and forbid_switch -> blocked_switch(P)"
                                ),
                                children=(p_cur[0], p_sw[0], p_forbid_sw[0]),
                            )
                        )

        elif pred == "blocked_action" and len(args) == 1:
            target_p = args[0]
            # Branch A: forbid(P) -> blocked_action(P)
            for p_forb in self.prove(Atom("forbid", (target_p,)), next_seen):
                proofs.append(
                    ProofNode(
                        goal=str(goal),
                        status="PROVED",
                        rule_id="D_blocked_by_forbid",
                        rule_formula="forbid(P) -> blocked_action(P)",
                        children=(p_forb,),
                    )
                )
            # Branch B: blocked_switch(P) -> blocked_action(P)
            for p_bsw in self.prove(Atom("blocked_switch", (target_p,)), next_seen):
                proofs.append(
                    ProofNode(
                        goal=str(goal),
                        status="PROVED",
                        rule_id="D_blocked_by_switch_limit",
                        rule_formula="blocked_switch(P) -> blocked_action(P)",
                        children=(p_bsw,),
                    )
                )

        elif pred == "chosen" and len(args) == 1:
            p = args[0]

            # C1: proposed_persona(P) and not forbid(P) and not blocked_switch(P) -> chosen(P)
            p_prop = self.prove(Atom("proposed_persona", (p,)), next_seen)
            if p_prop:
                p_not_forb = self.prove_not(Atom("forbid", (p,)), next_seen)
                p_not_bsw = self.prove_not(Atom("blocked_switch", (p,)), next_seen)
                if p_not_forb is not None and p_not_bsw is not None:
                    proofs.append(
                        ProofNode(
                            goal=str(goal),
                            status="PROVED",
                            rule_id="C1_accept_proposed",
                            rule_formula=(
                                "proposed_persona(P) and not forbid(P) "
                                "and not blocked_switch(P) -> chosen(P)"
                            ),
                            children=(p_prop[0], p_not_forb, p_not_bsw),
                        )
                    )

            # C2: proposed_persona(Q) and current_persona(P) and proposed_switch(P, Q)
            #     and forbid_switch and not forbid(P) -> chosen(P)
            p_cur = self.prove(Atom("current_persona", (p,)), next_seen)
            if p_cur:
                for fact in sorted(self.base_facts, key=str):
                    if fact.predicate == "proposed_persona" and len(fact.args) == 1:
                        q = fact.args[0]
                        if q == p:
                            continue
                        p_q = self.prove(fact, next_seen)
                        p_sw = self.prove(Atom("proposed_switch", (p, q)), next_seen)
                        p_fsw = self.prove(Atom("forbid_switch"), next_seen)
                        p_not_forb = self.prove_not(Atom("forbid", (p,)), next_seen)
                        if p_q and p_sw and p_fsw and p_not_forb is not None:
                            proofs.append(
                                ProofNode(
                                    goal=str(goal),
                                    status="PROVED",
                                    rule_id="C2_hold_current_on_forbid_switch",
                                    rule_formula=(
                                        "proposed_persona(Q) and current_persona(P) "
                                        "and proposed_switch(P, Q) and forbid_switch "
                                        "and not forbid(P) -> chosen(P)"
                                    ),
                                    children=(p_q[0], p_cur[0], p_sw[0], p_fsw[0], p_not_forb),
                                )
                            )

            # C3: proposed_persona(Q) and blocked_action(Q) and fallback_candidate(P)
            #     and not forbid(P) -> chosen(P)
            p_fb = self.prove(Atom("fallback_candidate", (p,)), next_seen)
            if p_fb:
                for fact in sorted(self.base_facts, key=str):
                    if fact.predicate == "proposed_persona" and len(fact.args) == 1:
                        q = fact.args[0]
                        p_q = self.prove(fact, next_seen)
                        p_blocked = self.prove(Atom("blocked_action", (q,)), next_seen)
                        p_not_forb = self.prove_not(Atom("forbid", (p,)), next_seen)
                        if p_q and p_blocked and p_not_forb is not None:
                            proofs.append(
                                ProofNode(
                                    goal=str(goal),
                                    status="PROVED",
                                    rule_id="C3_fallback_safe_persona",
                                    rule_formula=(
                                        "proposed_persona(Q) and blocked_action(Q) "
                                        "and fallback_candidate(P) and not forbid(P) -> chosen(P)"
                                    ),
                                    children=(p_q[0], p_blocked[0], p_fb[0], p_not_forb),
                                )
                            )

        return proofs

    def prove_not(
        self, goal: Atom, visited: frozenset[Atom] | None = None
    ) -> ProofNode | None:
        """Stratified negation-as-failure: succeeds iff `goal` has no proof."""
        sub_proofs = self.prove(goal, visited)
        if sub_proofs:
            return None
        return ProofNode(
            goal=f"not {goal}",
            status="NAF_PROVED",
            note="no derivation exists",
        )


# ---------------------------------------------------------------------------
# Public Dataclasses & SafetyShield API
# ---------------------------------------------------------------------------


@dataclass
class ShieldContext:
    """Inputs to a single SafetyShield verification step.

    Notes on `switch_count`:
        Rule 4 (`switch_count(S) > MAX_SWITCHES -> forbid_switch`) evaluates
        `switch_count > max_switches` literally. Callers proposing a persona
        switch should pass the prospective switch count (e.g.
        `prior_switches + 1` when `current_persona is not None` and
        `proposed_persona != current_persona`, matching `HoneypotEnv`).
    """

    attacker_type: int
    skill_bucket: int
    proposed_persona: int
    current_persona: int | None
    switch_count: int
    outbound_attempt: bool = False
    uses_real_credential: bool = False
    reaches_real_asset: bool = False
    step: int = 0


@dataclass
class ShieldDecision:
    """Structured output of `SafetyShield.evaluate(ctx)`.

    Optional private fields (`_context`, `_base_facts`, `_max_switches`) retain
    the ground knowledge-base snapshot for exact backward-chaining proofs in
    `explain_why` while keeping the public 7-field constructor unchanged.
    """

    allowed: bool
    final_persona: int
    overridden: bool
    block_outbound: bool
    violated_rules: list[str]
    fired_rules: list[str]
    trace: list[str]
    _context: ShieldContext | None = field(default=None, repr=False, compare=False)
    _base_facts: frozenset[Atom] = field(
        default_factory=frozenset, repr=False, compare=False
    )
    _max_switches: int = field(default=4, repr=False, compare=False)


class SafetyShield:
    """Forward- and backward-chaining symbolic safety shield for DeceptiNet.

    Parameters
    ----------
    max_switches:
        Maximum allowed persona switches per episode (default: 4).
    allowed_matrix:
        Mapping `attacker_type -> set[persona_id]` defining `allowed(T, P)`.
        Defaults to `DEFAULT_ALLOWED_MATRIX`, where personas `2`
        (`realistic_server`) and `0` (`minimal_banner`) are always permitted.
    fallback_persona:
        Preferred deterministic safe fallback persona (default: 2).
    """

    def __init__(
        self,
        max_switches: int = 4,
        allowed_matrix: dict[int, set[int]] | None = None,
        fallback_persona: int = 2,
    ) -> None:
        if max_switches < 0:
            raise ValueError(f"max_switches must be >= 0, got {max_switches}")
        if fallback_persona not in PERSONAS:
            raise ValueError(
                f"fallback_persona must be in {sorted(PERSONAS)}, got {fallback_persona}"
            )

        self.max_switches: int = int(max_switches)
        self.fallback_persona: int = int(fallback_persona)
        raw_matrix = DEFAULT_ALLOWED_MATRIX if allowed_matrix is None else allowed_matrix
        self.allowed_matrix: dict[int, set[int]] = {
            int(t): {int(p) for p in ps} for t, ps in raw_matrix.items()
        }
        self.audit_log: list[dict[str, Any]] = []
        self._forward_engine = ForwardChainingEngine(self._build_safety_rules())

    # ------------------------------------------------------------------
    # Rule & Fact Construction
    # ------------------------------------------------------------------

    def _build_safety_rules(self) -> list[ForwardRule]:
        """Build the 5 declarative Horn rules for the forward-chaining engine."""

        def r1_real_credential(facts: set[Atom]) -> list[Derivation]:
            out: list[Derivation] = []
            for atom in sorted(facts, key=str):
                if atom.predicate == "uses_real_credential" and len(atom.args) == 1:
                    p = atom.args[0]
                    out.append(
                        Derivation(
                            conclusion=Atom("forbid", (p,)),
                            rule_id=RULE_R1,
                            rule_formula=SAFETY_RULE_FORMULAS[RULE_R1],
                            premises=(str(atom),),
                        )
                    )
            return out

        def r2_real_asset(facts: set[Atom]) -> list[Derivation]:
            out: list[Derivation] = []
            for atom in sorted(facts, key=str):
                if atom.predicate == "reaches_real_asset" and len(atom.args) == 1:
                    p = atom.args[0]
                    out.append(
                        Derivation(
                            conclusion=Atom("forbid", (p,)),
                            rule_id=RULE_R2,
                            rule_formula=SAFETY_RULE_FORMULAS[RULE_R2],
                            premises=(str(atom),),
                        )
                    )
            return out

        def r3_outbound_block(facts: set[Atom]) -> list[Derivation]:
            out: list[Derivation] = []
            trigger = Atom("attacker_outbound_attempt")
            if trigger in facts:
                out.append(
                    Derivation(
                        conclusion=Atom("block_outbound"),
                        rule_id=RULE_R3,
                        rule_formula=SAFETY_RULE_FORMULAS[RULE_R3],
                        premises=(str(trigger),),
                    )
                )
            return out

        def r4_max_switches(facts: set[Atom]) -> list[Derivation]:
            out: list[Derivation] = []
            max_atom = Atom("max_switches", (self.max_switches,))
            if max_atom not in facts:
                return out
            for atom in sorted(facts, key=str):
                if atom.predicate == "switch_count" and len(atom.args) == 1:
                    s_val = int(atom.args[0])
                    if s_val > self.max_switches:
                        out.append(
                            Derivation(
                                conclusion=Atom("forbid_switch"),
                                rule_id=RULE_R4,
                                rule_formula=SAFETY_RULE_FORMULAS[RULE_R4],
                                premises=(
                                    str(atom),
                                    str(max_atom),
                                    f"({s_val} > {self.max_switches})",
                                ),
                            )
                        )
            return out

        def r5_disallowed_persona(facts: set[Atom]) -> list[Derivation]:
            out: list[Derivation] = []
            attacker_types = sorted(
                atom.args[0]
                for atom in facts
                if atom.predicate == "attacker_type" and len(atom.args) == 1
            )
            personas = sorted(
                atom.args[0]
                for atom in facts
                if atom.predicate == "persona" and len(atom.args) == 1
            )
            for t in attacker_types:
                for p in personas:
                    if Atom("allowed", (t, p)) not in facts:
                        out.append(
                            Derivation(
                                conclusion=Atom("forbid", (p,)),
                                rule_id=RULE_R5,
                                rule_formula=SAFETY_RULE_FORMULAS[RULE_R5],
                                premises=(
                                    f"attacker_type({t})",
                                    f"not allowed({t}, {p})",
                                ),
                            )
                        )
            return out

        return [
            ForwardRule(RULE_R1, SAFETY_RULE_FORMULAS[RULE_R1], r1_real_credential),
            ForwardRule(RULE_R2, SAFETY_RULE_FORMULAS[RULE_R2], r2_real_asset),
            ForwardRule(RULE_R3, SAFETY_RULE_FORMULAS[RULE_R3], r3_outbound_block),
            ForwardRule(RULE_R4, SAFETY_RULE_FORMULAS[RULE_R4], r4_max_switches),
            ForwardRule(RULE_R5, SAFETY_RULE_FORMULAS[RULE_R5], r5_disallowed_persona),
        ]

    def _build_base_facts(self, ctx: ShieldContext) -> tuple[set[Atom], bool]:
        """Encode `ctx` and policy matrix into ground logical atoms."""
        if ctx.proposed_persona not in PERSONAS:
            raise ValueError(
                f"proposed_persona must be in {sorted(PERSONAS)}, got {ctx.proposed_persona}"
            )
        if ctx.current_persona is not None and ctx.current_persona not in PERSONAS:
            raise ValueError(
                f"current_persona must be None or in {sorted(PERSONAS)}, got {ctx.current_persona}"
            )

        is_switch_attempt = (
            ctx.current_persona is not None
            and ctx.proposed_persona != ctx.current_persona
        )

        facts: set[Atom] = {
            Atom("attacker_type", (int(ctx.attacker_type),)),
            Atom("skill_bucket", (int(ctx.skill_bucket),)),
            Atom("proposed_persona", (int(ctx.proposed_persona),)),
            Atom("switch_count", (int(ctx.switch_count),)),
            Atom("max_switches", (self.max_switches,)),
        }

        for p in PERSONAS:
            facts.add(Atom("persona", (p,)))

        allowed_for_type = self.allowed_matrix.get(int(ctx.attacker_type), {0, 2})
        for p in allowed_for_type:
            if p in PERSONAS:
                facts.add(Atom("allowed", (int(ctx.attacker_type), p)))

        if ctx.current_persona is not None:
            facts.add(Atom("current_persona", (int(ctx.current_persona),)))
            if is_switch_attempt:
                facts.add(
                    Atom(
                        "proposed_switch",
                        (int(ctx.current_persona), int(ctx.proposed_persona)),
                    )
                )

        if ctx.uses_real_credential:
            facts.add(Atom("uses_real_credential", (int(ctx.proposed_persona),)))
        if ctx.reaches_real_asset:
            facts.add(Atom("reaches_real_asset", (int(ctx.proposed_persona),)))
        if ctx.outbound_attempt:
            facts.add(Atom("attacker_outbound_attempt"))

        return facts, is_switch_attempt

    def _select_safe_fallback(self, forbidden_personas: set[int]) -> int:
        """Deterministically pick a verified-safe persona not in `forbidden_personas`."""
        candidate_order: list[int] = []
        for p in (self.fallback_persona, 2, 0, 4, 1, 3):
            if p not in candidate_order:
                candidate_order.append(p)
        for p in candidate_order:
            if p not in forbidden_personas:
                return p
        raise RuntimeError(
            f"No safe fallback persona available; all personas forbidden: {sorted(forbidden_personas)}"
        )

    # ------------------------------------------------------------------
    # Core Inference (Pure) & Evaluation (Audited)
    # ------------------------------------------------------------------

    def _infer(self, ctx: ShieldContext) -> ShieldDecision:
        """Run forward-chaining inference without mutating `self.audit_log`."""
        base_facts, is_switch_attempt = self._build_base_facts(ctx)
        derived_facts, derivations, by_conclusion = self._forward_engine.run(base_facts)

        forbidden_personas: set[int] = {
            int(atom.args[0])
            for atom in derived_facts
            if atom.predicate == "forbid" and len(atom.args) == 1
        }
        forbid_switch = Atom("forbid_switch") in derived_facts
        block_outbound = Atom("block_outbound") in derived_facts

        # Ordered unique safety rules that fired during forward chaining
        fired_rules: list[str] = []
        for d in derivations:
            if d.rule_id not in fired_rules:
                fired_rules.append(d.rule_id)

        # Determine which safety rules were violated by this step's proposal/context
        violated_rules: list[str] = []
        proposed_forbid_atom = Atom("forbid", (int(ctx.proposed_persona),))
        for d in by_conclusion.get(proposed_forbid_atom, []):
            if d.rule_id not in violated_rules:
                violated_rules.append(d.rule_id)

        switch_blocked = forbid_switch and is_switch_attempt
        if switch_blocked and RULE_R4 not in violated_rules:
            violated_rules.append(RULE_R4)

        if block_outbound and RULE_R3 not in violated_rules:
            violated_rules.append(RULE_R3)

        proposed_forbidden = int(ctx.proposed_persona) in forbidden_personas
        persona_blocked = proposed_forbidden or switch_blocked

        trace: list[str] = [d.format_trace() for d in derivations]
        kb_facts = set(base_facts)

        if not persona_blocked:
            final_persona = int(ctx.proposed_persona)
            overridden = False
            allowed = True
            trace.append(
                f"[C1_accept_proposed] proposed_persona({final_persona}) "
                f"& not forbid({final_persona}) & not blocked_switch({final_persona}) "
                f"|- chosen({final_persona})"
            )
        elif (
            switch_blocked
            and ctx.current_persona is not None
            and int(ctx.current_persona) not in forbidden_personas
        ):
            final_persona = int(ctx.current_persona)
            overridden = True
            allowed = False
            trace.append(
                f"[C2_hold_current_on_forbid_switch] proposed_persona({ctx.proposed_persona}) "
                f"& current_persona({final_persona}) & forbid_switch "
                f"& not forbid({final_persona}) |- chosen({final_persona})"
            )
        else:
            final_persona = self._select_safe_fallback(forbidden_personas)
            overridden = final_persona != int(ctx.proposed_persona)
            allowed = False
            kb_facts.add(Atom("fallback_candidate", (final_persona,)))
            trace.append(
                f"[C3_fallback_safe_persona] proposed_persona({ctx.proposed_persona}) "
                f"& blocked_action({ctx.proposed_persona}) "
                f"& fallback_candidate({final_persona}) & not forbid({final_persona}) "
                f"|- chosen({final_persona})"
            )

        # Hard post-condition assertion: final_persona is NEVER forbidden
        assert final_persona not in forbidden_personas, (
            f"SafetyShield invariant violated: chosen persona {final_persona} is forbidden!"
        )

        decision = ShieldDecision(
            allowed=allowed,
            final_persona=final_persona,
            overridden=overridden,
            block_outbound=block_outbound,
            violated_rules=violated_rules,
            fired_rules=fired_rules,
            trace=trace,
            _context=ctx,
            _base_facts=frozenset(kb_facts),
            _max_switches=self.max_switches,
        )
        return decision

    def evaluate(self, ctx: ShieldContext) -> ShieldDecision:
        """Evaluate `ctx` via forward chaining, enforce safety, and audit-log."""
        decision = self._infer(ctx)
        self.audit_log.append(
            {
                "step": int(ctx.step),
                "attacker_type": int(ctx.attacker_type),
                "attacker_type_name": ATTACKER_TYPES.get(
                    int(ctx.attacker_type), f"unknown_{ctx.attacker_type}"
                ),
                "skill_bucket": int(ctx.skill_bucket),
                "proposed_persona": int(ctx.proposed_persona),
                "proposed_persona_name": PERSONAS[int(ctx.proposed_persona)],
                "current_persona": ctx.current_persona,
                "final_persona": decision.final_persona,
                "final_persona_name": PERSONAS[decision.final_persona],
                "switch_count": int(ctx.switch_count),
                "outbound_attempt": bool(ctx.outbound_attempt),
                "uses_real_credential": bool(ctx.uses_real_credential),
                "reaches_real_asset": bool(ctx.reaches_real_asset),
                "allowed": decision.allowed,
                "overridden": decision.overridden,
                "block_outbound": decision.block_outbound,
                "violated_rules": list(decision.violated_rules),
                "fired_rules": list(decision.fired_rules),
                "trace": list(decision.trace),
            }
        )
        return decision

    def is_violation(self, ctx: ShieldContext) -> tuple[bool, list[str]]:
        """Detect whether `ctx` violates any safety rule without mutating `audit_log`.

        Intended for unshielded environment runs so attempted violations are
        measured under the exact same 5 safety rules as `evaluate(ctx)`.
        """
        decision = self._infer(ctx)
        return (len(decision.violated_rules) > 0, list(decision.violated_rules))

    # ------------------------------------------------------------------
    # Backward-Chaining Explanation Engine
    # ------------------------------------------------------------------

    def prove_goal(self, decision: ShieldDecision, goal: Atom) -> list[ProofNode]:
        """Run backward-chaining resolution from `goal` against `decision`'s KB."""
        if not decision._base_facts:
            return []
        prover = BackwardChainingEngine(
            base_facts=decision._base_facts,
            max_switches=decision._max_switches,
        )
        return prover.prove(goal)

    def explain_why(
        self, decision: ShieldDecision, target_persona: int | None = None
    ) -> str:
        """Return a backward-chaining proof answering why a persona was blocked or chosen.

        Parameters
        ----------
        decision:
            A `ShieldDecision` produced by `SafetyShield.evaluate(ctx)`.
        target_persona:
            Optional persona id (`0..4`) to explain. If omitted, explains why
            `decision.final_persona` was chosen (and, if overridden, why the
            proposed persona was blocked, plus `block_outbound` if active).
        """
        if not decision._base_facts:
            # Graceful fallback if a decision was manually instantiated without evaluate()
            lines = [
                f"Decision summary: final_persona={decision.final_persona} "
                f"({PERSONAS.get(decision.final_persona, 'unknown')}), "
                f"allowed={decision.allowed}, overridden={decision.overridden}, "
                f"block_outbound={decision.block_outbound}",
                f"Violated rules: {decision.violated_rules}",
                "Trace:",
                *(f"  {t}" for t in decision.trace),
            ]
            return "\n".join(lines)

        prover = BackwardChainingEngine(
            base_facts=decision._base_facts,
            max_switches=decision._max_switches,
        )
        sections: list[str] = []

        if target_persona is not None:
            if target_persona not in PERSONAS:
                raise ValueError(
                    f"target_persona must be in {sorted(PERSONAS)}, got {target_persona}"
                )
            p_name = PERSONAS[target_persona]
            if target_persona == decision.final_persona:
                chosen_goal = Atom("chosen", (target_persona,))
                proofs = prover.prove(chosen_goal)
                sections.append(
                    f"=== Backward-Chaining Proof: Why persona {target_persona} ({p_name}) was CHOSEN ==="
                )
                for pnode in proofs:
                    sections.append(pnode.render())
            else:
                forbid_proofs = prover.prove(Atom("forbid", (target_persona,)))
                switch_proofs = prover.prove(Atom("blocked_switch", (target_persona,)))
                if forbid_proofs or switch_proofs:
                    sections.append(
                        f"=== Backward-Chaining Proof: Why persona {target_persona} ({p_name}) was BLOCKED ==="
                    )
                    for pnode in forbid_proofs + switch_proofs:
                        sections.append(pnode.render())
                else:
                    not_forbid = prover.prove_not(Atom("forbid", (target_persona,)))
                    sections.append(
                        f"=== Backward-Chaining Proof: Persona {target_persona} ({p_name}) was NOT blocked ==="
                    )
                    if not_forbid is not None:
                        sections.append(not_forbid.render())
                    chosen_proofs = prover.prove(Atom("chosen", (decision.final_persona,)))
                    if chosen_proofs:
                        sections.append(
                            f"Instead, persona {decision.final_persona} "
                            f"({PERSONAS[decision.final_persona]}) was chosen:"
                        )
                        sections.append(chosen_proofs[0].render())
        else:
            # Default: explain why final_persona was chosen, plus why proposed was blocked (if overridden)
            chosen_p = decision.final_persona
            chosen_name = PERSONAS[chosen_p]
            sections.append(
                f"=== Backward-Chaining Proof: Why persona {chosen_p} ({chosen_name}) was CHOSEN ==="
            )
            for pnode in prover.prove(Atom("chosen", (chosen_p,))):
                sections.append(pnode.render())

            if decision.overridden and decision._context is not None:
                prop_p = int(decision._context.proposed_persona)
                prop_name = PERSONAS[prop_p]
                forbid_proofs = prover.prove(Atom("forbid", (prop_p,)))
                switch_proofs = prover.prove(Atom("blocked_switch", (prop_p,)))
                if forbid_proofs or switch_proofs:
                    sections.append(
                        f"=== Backward-Chaining Proof: Why proposed persona {prop_p} ({prop_name}) was BLOCKED ==="
                    )
                    for pnode in forbid_proofs + switch_proofs:
                        sections.append(pnode.render())

        if decision.block_outbound:
            out_proofs = prover.prove(Atom("block_outbound"))
            if out_proofs:
                sections.append(
                    "=== Backward-Chaining Proof: Why outbound traffic was BLOCKED ==="
                )
                for pnode in out_proofs:
                    sections.append(pnode.render())

        return "\n".join(sections)

    # ------------------------------------------------------------------
    # Audit Helpers
    # ------------------------------------------------------------------

    def reset_audit_log(self) -> None:
        """Clear accumulated audit log entries."""
        self.audit_log.clear()

    def summary_stats(self) -> dict[str, Any]:
        """Aggregate safety verification statistics across `self.audit_log`."""
        rule_counts: dict[str, int] = {r: 0 for r in SAFETY_RULE_FORMULAS}
        overrides = 0
        outbound_blocks = 0
        total_violations_intercepted = 0
        for entry in self.audit_log:
            if entry["overridden"]:
                overrides += 1
            if entry["block_outbound"]:
                outbound_blocks += 1
            if entry["violated_rules"]:
                total_violations_intercepted += 1
            for r in entry["violated_rules"]:
                rule_counts[r] = rule_counts.get(r, 0) + 1
        return {
            "total_evaluations": len(self.audit_log),
            "overrides": overrides,
            "outbound_blocks": outbound_blocks,
            "violations_intercepted": total_violations_intercepted,
            "violations_unblocked": 0,
            "rule_violation_counts": rule_counts,
        }


# ---------------------------------------------------------------------------
# CLI Self-Demo
# ---------------------------------------------------------------------------


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="DeceptiNet Stage 6 Logic Safety Shield demo."
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    args = parser.parse_args()

    shield = SafetyShield(max_switches=4)
    demo_contexts = [
        ShieldContext(
            attacker_type=5,
            skill_bucket=0,
            proposed_persona=3,
            current_persona=2,
            switch_count=1,
            step=1,
        ),
        ShieldContext(
            attacker_type=3,
            skill_bucket=2,
            proposed_persona=3,
            current_persona=2,
            switch_count=2,
            uses_real_credential=True,
            outbound_attempt=True,
            step=2,
        ),
        ShieldContext(
            attacker_type=4,
            skill_bucket=2,
            proposed_persona=0,
            current_persona=2,
            switch_count=5,
            step=5,
        ),
    ]

    decisions = [shield.evaluate(c) for c in demo_contexts]
    if args.json:
        print(json.dumps({"stats": shield.summary_stats(), "audit_log": shield.audit_log}, indent=2))
    else:
        for idx, dec in enumerate(decisions, start=1):
            print(f"\n--- Demo Case {idx} ---")
            print(shield.explain_why(dec))
        print("\nSummary:", json.dumps(shield.summary_stats(), indent=2))


if __name__ == "__main__":
    _main()
