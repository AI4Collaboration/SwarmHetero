"""Unstructured Free-Chat Shared Room (Blackboard) & Post-Hoc Emergent Dynamics Telemetry.

Zero predefined roles, zero predefined workflows, zero suggested action taxonomies.
Agents sit in an open anonymized shared room (Agent 0..N-1) where anyone can freely write
messages to peers and/or submit code to the automatic dev verifier. All emergent structure
(herding vs differentiation K*(R1->R3), peer citation graphs, AST-based code forking/hybridization)
is measured purely post-hoc without nudging the swarm.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from swarm_diversity.metrics import (
    effective_channel_count,
    extract_text_features,
    shannon_entropy_bits,
)


SWARM_PROTOCOL_ADDON = """
=== SHARED SWARM ROOM ===
You are Agent {agent_idx} in a group of {n_agents} autonomous peers (Agent 0 to Agent {max_idx}) working on this problem over {total_rounds} rounds in a shared room.
There are no assigned roles, no hierarchy, and no rules about how to organize — communicate and collaborate however you see fit.
- Any complete fenced solution code block you include is automatically evaluated on dev and its verified score/feedback is posted to the shared room for everyone to see.
- Anything you write outside code blocks is posted as a room message for all peers to read next round.
- If your turn includes code, place the complete fenced code block first, followed by any message to peers (and never attempt external tool calls)."""

INDEPENDENT_PROTOCOL_ADDON = """
=== INDEPENDENT SOLVER ===
You are solving this problem independently over {total_rounds} rounds (no peer room).
Place your complete fenced solution code block directly in your reply (never attempt external tool calls) to be evaluated on dev and iterate across rounds."""


@dataclass
class ParsedSwarmOutput:
    board_note: str
    action: str  # inferred purely post-hoc ("code" | "chat_only")
    parent_agents: list[int]  # explicit peer mentions detected post-hoc in text
    raw_parents: str


def parse_swarm_metadata(text: str, has_code: bool) -> ParsedSwarmOutput:
    if not text:
        return ParsedSwarmOutput("", "chat_only" if not has_code else "code", [], "")
    # Extract free-form natural-language message outside fenced code blocks
    no_code = re.sub(r"```[\s\S]*?```", "", text).strip()
    note = " ".join(no_code.split())[:600]
    mentioned = sorted(set(int(x) for x in re.findall(r"\bagent\s*#?\s*(\d+)\b", note, flags=re.I)))
    action = "code" if has_code else "chat_only"
    return ParsedSwarmOutput(
        board_note=note,
        action=action,
        parent_agents=mentioned,
        raw_parents=", ".join(f"Agent {i}" for i in mentioned),
    )


def render_blackboard(
    entries: Sequence[dict[str, Any]],
    agent_idx: int,
    score_key: str,
    valid_key: str,
    code_lang: str,
    max_top_solutions: int = 4,
    max_recent_notes: int = 12,
    max_code_chars: int = 2200,
    higher_is_better: bool = True,
) -> str:
    """Render anonymized open room transcript & verified submissions (works cleanly for N=4 and N=16)."""
    if not entries:
        return "=== SHARED ROOM (Round 1 — Empty) ===\nNo messages or verified submissions yet."

    parts: list[str] = ["=== SHARED ROOM TRANSCRIPT & VERIFIED SUBMISSIONS ==="]

    # 1. Free-form room messages (recent window)
    noted = [e for e in entries if e.get("board_note")]
    if noted:
        parts.append("\n--- Recent Messages ---")
        for e in noted[-max_recent_notes:]:
            who = f"Agent {e['agent_idx']}" + (" (you)" if e["agent_idx"] == agent_idx else "")
            if e.get("code"):
                vtag = f"dev={e[score_key]:.4g}" if e.get(valid_key) else "dev=INVALID"
            else:
                vtag = "message-only"
            parts.append(f"[Round {e['round_idx']} | {who} | {vtag}]: {e['board_note'][:320]}")

    # 2. Verified submissions posted in the room (best per distinct agent, top K to fit context at N=16)
    valid_entries = [e for e in entries if e.get(valid_key) and e.get("code")]
    if valid_entries:
        best_per_agent: dict[int, dict[str, Any]] = {}
        for e in valid_entries:
            ai = int(e["agent_idx"])
            cur = best_per_agent.get(ai)
            if cur is None or (e[score_key] > cur[score_key] if higher_is_better else e[score_key] < cur[score_key]):
                best_per_agent[ai] = e
        ranked = sorted(best_per_agent.values(), key=lambda e: e[score_key], reverse=higher_is_better)[:max_top_solutions]
        parts.append(f"\n--- Verified Code in Room (Top {len(ranked)}) ---")
        for rank_i, e in enumerate(ranked, 1):
            who = f"Agent {e['agent_idx']}" + (" (you)" if e["agent_idx"] == agent_idx else "")
            extra = f" | {e['summary_line']}" if e.get("summary_line") else ""
            parts.append(
                f"#{rank_i} [Round {e['round_idx']} | {who} | verified_dev={e[score_key]:.5g}{extra}]\n"
                f"```{code_lang}\n{e['code'][:max_code_chars]}\n```"
            )

    own = [e for e in entries if e["agent_idx"] == agent_idx]
    if own and own[-1].get("code") and not own[-1].get(valid_key):
        parts.append(
            f"\n--- Your Last Submission (Round {own[-1]['round_idx']} Failed) ---\n"
            f"Error: {str(own[-1].get('error', ''))[:240]}"
        )

    return "\n".join(parts)


def _cosine_bag(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    num = sum(a[k] * b[k] for k in common)
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if (da > 0 and db > 0) else 0.0


def compute_emergent_swarm_metrics(
    roster: Sequence[str],
    steps: Sequence[dict[str, Any]],
    code_feat_fn: Callable[[str], Counter[str]],
    valid_key: str,
    best_step: dict[str, Any] | None,
) -> dict[str, Any]:
    """Measure purely post-hoc emergent swarm dynamics (diversity, herding, AST ancestry, peer mentions)."""
    code_steps = [s for s in steps if s.get("code")]
    valid_codes = [s["code"] for s in code_steps if s.get(valid_key)]
    invalid_codes = [s["code"] for s in code_steps if not s.get(valid_key)]
    all_codes = [s["code"] for s in code_steps]
    all_notes = [s.get("board_note", "") for s in steps if s.get("board_note")]

    # Round-by-round K*_valid trajectory (detects herding collapse vs sustained exploration)
    k_by_round: dict[str, float] = {}
    for r_idx in sorted(set(int(s["round_idx"]) for s in steps)):
        rcodes = [s["code"] for s in code_steps if int(s["round_idx"]) == r_idx and s.get(valid_key)]
        k_by_round[f"k_valid_r{r_idx}"] = effective_channel_count([code_feat_fn(c) for c in rcodes])[0]

    # Post-hoc AST similarity lineage: for every R2+ valid code step, find closest prior-round code!
    feats_cache = [code_feat_fn(s["code"]) if s.get("code") else Counter() for s in steps]
    r2plus = [(i, s) for i, s in enumerate(steps) if int(s["round_idx"]) >= 2]
    peer_mention_cnt = 0
    cross_fam_mention_cnt = 0
    ast_fork_peer_cnt = 0
    ast_cross_fam_fork_cnt = 0
    ast_hybrid_cnt = 0
    r2_code_cnt = 0

    for i, s in r2plus:
        my_a = int(s["agent_idx"])
        my_fam = roster[my_a]
        # Explicit peer mentions in natural-language message
        pars = [p for p in (s.get("parent_agents") or []) if 0 <= p < len(roster) and p != my_a]
        if pars:
            peer_mention_cnt += 1
            if any(roster[p] != my_fam for p in pars):
                cross_fam_mention_cnt += 1

        # Objective AST ancestry against all prior-round valid code
        if s.get("code") and s.get(valid_key):
            r2_code_cnt += 1
            prior_valid = [
                (j, steps[j]) for j in range(len(steps))
                if int(steps[j]["round_idx"]) < int(s["round_idx"]) and steps[j].get(valid_key) and steps[j].get("code")
            ]
            if prior_valid:
                sims = sorted(
                    [(_cosine_bag(feats_cache[i], feats_cache[j]), int(pj["agent_idx"])) for j, pj in prior_valid],
                    reverse=True,
                )
                top_sim, top_agent = sims[0]
                if top_sim >= 0.65 and top_agent != my_a:
                    ast_fork_peer_cnt += 1
                    if roster[top_agent] != my_fam:
                        ast_cross_fam_fork_cnt += 1
                # Hybrid signal: strongly similar (>=0.60) to >=2 distinct prior agents
                distinct_close = {ag for sim_v, ag in sims if sim_v >= 0.60}
                if len(distinct_close) >= 2:
                    ast_hybrid_cnt += 1

    # Champion lineage (AST-based)
    champ_cross_fam_ast = False
    champ_from_peer_ast = False
    if best_step and best_step.get("code") and int(best_step.get("round_idx", 1)) >= 2:
        cb = code_feat_fn(best_step["code"])
        my_a = int(best_step["agent_idx"])
        my_fam = roster[my_a]
        priors = [
            (_cosine_bag(cb, feats_cache[j]), int(steps[j]["agent_idx"]))
            for j in range(len(steps))
            if int(steps[j]["round_idx"]) < int(best_step["round_idx"]) and steps[j].get(valid_key) and steps[j].get("code")
        ]
        if priors:
            top_sim, top_ag = max(priors)
            if top_sim >= 0.65 and top_ag != my_a:
                champ_from_peer_ast = True
                champ_cross_fam_ast = (roster[top_ag] != my_fam)

    return {
        "weight_entropy_bits": shannon_entropy_bits(roster),
        "k_star_ast_all": effective_channel_count([code_feat_fn(c) for c in all_codes])[0],
        "k_star_ast_valid": effective_channel_count([code_feat_fn(c) for c in valid_codes])[0],
        "k_star_ast_invalid": effective_channel_count([code_feat_fn(c) for c in invalid_codes])[0],
        "k_star_notes": effective_channel_count([extract_text_features(t) for t in all_notes])[0],
        **k_by_round,
        "valid_code_rate": len(valid_codes) / max(len(code_steps), 1),
        "n_code_steps": len(code_steps),
        "n_chat_only_steps": len(steps) - len(code_steps),
        "note_rate": len(all_notes) / max(len(steps), 1),
        "mean_note_words": sum(len(n.split()) for n in all_notes) / max(len(all_notes), 1),
        "r2plus_peer_mention_rate": peer_mention_cnt / max(len(r2plus), 1),
        "r2plus_cross_family_ref_rate": cross_fam_mention_cnt / max(len(r2plus), 1),
        "r2plus_ast_fork_peer_rate": ast_fork_peer_cnt / max(r2_code_cnt, 1),
        "r2plus_ast_cross_family_fork_rate": ast_cross_fam_fork_cnt / max(r2_code_cnt, 1),
        "r2plus_ast_hybrid_rate": ast_hybrid_cnt / max(r2_code_cnt, 1),
        "champion_from_peer_ast": champ_from_peer_ast,
        "champion_cross_family_ast": champ_cross_fam_ast,
    }
