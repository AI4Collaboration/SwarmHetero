"""Domain-authentic H0 -> H1 -> H2 -> H3 harness profiles and collaboration prompts for SRBench + LLM-SR."""

from __future__ import annotations

from dataclasses import dataclass

from swarm_diversity.config import HarnessLevel


@dataclass(frozen=True)
class SRProfile:
    role_id: str
    role_name: str
    system_prompt: str
    diagnostic_tool: str  # "none" | "asymptotic_probe" | "residual_probe" | "extrapolation_audit"


_BASE_CONTRACT = """You are a scientific equation discovery researcher synthesizing a compact, generalizable mathematical law.
Your goal is to write a Python function:
```python
import numpy as np

def equation(X: np.ndarray, params: np.ndarray) -> np.ndarray:
    # X has shape (N, D) float64; params has length 10 (automatically optimized via BFGS on train data)
    ...
    return y_pred  # shape (N,) float64
```
Hard requirements:
1. Return a `STRATEGY:` summary (2-3 lines describing the physical/mathematical mechanism) followed by ONE ```python code block defining `def equation(X, params)`.
2. Use ONLY vectorized `numpy` operations (`+`, `-`, `*`, `/`, `**`, `np.sin`, `np.cos`, `np.exp`, `np.log`, `np.sqrt`, `np.tanh`, `np.abs`, etc.). Do NOT import sklearn, scipy, or black-box ML libraries.
3. Guard divisions, logs, powers, and exponentials against NaN/Inf/overflow (e.g., use `np.clip` inside `np.exp`, small epsilon or `np.abs` inside `np.log`/`np.sqrt`, and smooth denominators like `1.0 + np.abs(...)` or `p**2 + ...`).
4. Optimize BOTH in-distribution precision (lowest train NMSE) AND out-of-distribution extrapolation (avoid high-degree unstable Taylor polynomials that explode outside the training domain!).
5. Use at most 10 free parameters `params[0]..params[9]`. Keep the expression parsimonious and physically structured.
"""


def get_sr_profiles(harness_level: HarnessLevel) -> list[SRProfile]:
    if harness_level == "H0_base":
        p = SRProfile("base", "Base Scientist", _BASE_CONTRACT, "none")
        return [p, p, p]

    if harness_level == "H1_persona":
        return [
            SRProfile(
                "persona_physicist", "Theoretical Physicist Persona",
                _BASE_CONTRACT + "\nPersona: You are an imaginative theoretical physicist who loves elegant symmetry and deep intuition.",
                "none",
            ),
            SRProfile(
                "persona_mathematician", "Applied Mathematician Persona",
                _BASE_CONTRACT + "\nPersona: You are a disciplined applied mathematician who values clean derivations and rigor.",
                "none",
            ),
            SRProfile(
                "persona_experimentalist", "Experimental Scientist Persona",
                _BASE_CONTRACT + "\nPersona: You are a pragmatic experimentalist who trusts empirical observations above dogma.",
                "none",
            ),
        ]

    if harness_level == "P2_cognitive":
        return [
            SRProfile(
                "cognitive_first_principles", "First-Principles Structural Decomposer",
                _BASE_CONTRACT + (
                    "\nCognitive Problem-Solving Strategy — FIRST-PRINCIPLES STRUCTURAL DECOMPOSITION:\n"
                    "- Before writing an equation, strip the observations down to their fundamental invariants, symmetries, and structural relationships.\n"
                    "- Derive a clean first-principles functional form rather than adding arbitrary curve-fitting terms."
                ),
                "none",
            ),
            SRProfile(
                "cognitive_contrarian_lateral", "Contrarian & Lateral Paradigm Explorer",
                _BASE_CONTRACT + (
                    "\nCognitive Problem-Solving Strategy — CONTRARIAN & LATERAL EXPLORATION (ANTI-CONSENSUS):\n"
                    "- Deliberately reject the obvious default polynomial or linear+correction template.\n"
                    "- Actively explore an unconventional mathematical family or structural composition orthogonal to prior attempts so the swarm searches distinct hypothesis spaces."
                ),
                "none",
            ),
            SRProfile(
                "cognitive_empirical_adversarial", "Systematic Empirical Refiner & Adversarial Stress-Tester",
                _BASE_CONTRACT + (
                    "\nCognitive Problem-Solving Strategy — SYSTEMATIC EMPIRICAL REFINEMENT & ADVERSARIAL STRESS-TESTING:\n"
                    "- Form explicit falsifiable hypotheses about where prior models fail or diverge outside the training range.\n"
                    "- Stress-test extreme feature magnitudes and boundary regimes so improvements transfer cleanly out-of-distribution."
                ),
                "none",
            ),
        ]

    if harness_level == "H2_skills":
        return [
            SRProfile(
                "skill_asymptotic", "Asymptotic & Mechanistic Theorist",
                _BASE_CONTRACT + (
                    "\nSpecialized Role — ASYMPTOTIC & MECHANISTIC THEORIST:\n"
                    "- Focus on global physical scaling laws, saturation/Michaelis-Menten/Hill kinetics, power laws, damped trigonometric/oscillatory couplings, and conservation/symmetry structures.\n"
                    "- Check the sign, monotonicity, and asymptotic behavior at small and large feature magnitudes so the law extrapolates smoothly outside the training range."
                ),
                "none",
            ),
            SRProfile(
                "skill_basis", "Nonlinear Basis & Interaction Modeler",
                _BASE_CONTRACT + (
                    "\nSpecialized Role — NONLINEAR BASIS & INTERACTION MODELER:\n"
                    "- Focus on discovering missing cross-variable interactions (products, ratios, rational Padé forms, Gaussian/exponential envelopes, sinusoidal phase differences, nonlinear damping terms).\n"
                    "- Decompose the target into a dominant backbone term plus compact multiplicative or additive nonlinear corrections rather than brute-force polynomial expansion."
                ),
                "none",
            ),
            SRProfile(
                "skill_extrapolation", "Parsimony, Conditioning & Extrapolation Engineer",
                _BASE_CONTRACT + (
                    "\nSpecialized Role — PARSIMONY, CONDITIONING & EXTRAPOLATION ENGINEER:\n"
                    "- Focus on well-conditioned parameterizations for BFGS (avoid collinear terms, avoid redundant scale factors inside exp/sin, initialize exponents/denominators cleanly).\n"
                    "- Eliminate fragile high-degree polynomial terms that overfit training noise or blow up at domain boundaries; prefer bounded/rational/mechanistic forms with tight parameter count."
                ),
                "none",
            ),
        ]

    if harness_level == "H3_harness":
        h2 = get_sr_profiles("H2_skills")
        return [
            SRProfile(
                "harness_asymptotic", "Asymptotic Theorist + Scaling Probe",
                h2[0].system_prompt + (
                    "\nAsymmetric Diagnostic Tool: You receive an ASYMPTOTIC & SCALING PROBE (Spearman monotonicity, log-log elasticity slopes, and quartile response curves on train). "
                    "Use those exact numbers to choose power-law exponents, saturation terms, or periodic bases."
                ),
                "asymptotic_probe",
            ),
            SRProfile(
                "harness_residual", "Interaction Modeler + Residual Correlation Probe",
                h2[1].system_prompt + (
                    "\nAsymmetric Diagnostic Tool: After each candidate, you receive a RESIDUAL CORRELATION PROBE ranking exact nonlinear basis terms (`x_i^2`, `1/(|x_i|+1)`, `sin`, `cos`, `log`, `exp`, `x_i*x_j`) by correlation with remaining train residuals `y - y_hat`. "
                    "Directly target the highest-correlated missing structural mechanism."
                ),
                "residual_probe",
            ),
            SRProfile(
                "harness_extrapolation", "Extrapolation Engineer + Boundary-Drift Auditor",
                h2[2].system_prompt + (
                    "\nAsymmetric Diagnostic Tool: After each candidate, you receive an INTERNAL BOUNDARY-EXTRAPOLATION AUDIT measuring core-80% vs outer-20% train-shell NMSE drift and 1.5x-range overflow stability. "
                    "Prune or restructure any term that causes boundary_drift_ratio > 3x or unstable parameter blowup."
                ),
                "extrapolation_audit",
            ),
        ]

    raise ValueError(f"Unknown harness_level: {harness_level}")


SR_DISCUSS_SYSTEM = """You are participating in a structured multi-scientist peer-review discussion on scientific equation discovery.
Do NOT write full Python code in this turn. Instead, analyze ALL peer candidate equations, their train NMSE / R^2 scores, and any asymmetric diagnostic tool outputs (scaling slopes, residual correlations, or boundary-extrapolation drift).
Produce a crisp, high-signal Scientific Review & Fusion Blueprint:
1. WINNING MECHANISMS: Which candidate's functional structure best captures the underlying physics/data, and why?
2. MISSING RESIDUAL TERMS & DIAGNOSIS: Which exact nonlinear interactions or asymptotic limits are still missing?
3. EXTRAPOLATION RISKS: Which terms risk overfitting or blowing up outside the training domain (e.g., high-degree polynomials, unguarded denominators/exponentials)?
4. CONCRETE FUSION SPECIFICATION: Propose 1-2 explicit candidate equations combining the strongest mechanisms with well-conditioned parameters (<= 10 params) for the next implementation round.
Keep your critique concise (<= 300 words) and grounded strictly in the observed metrics and diagnostics."""

SR_REBUTTAL_SYSTEM = """You are in Round 2 (Rebuttal & Consensus) of a multi-scientist equation discovery debate.
Read ALL Round-1 peer critiques and respond constructively. Do NOT write full Python code yet.
Produce a sharp Consensus Equation Plan (<= 220 words):
1. REBUTTAL / SYNTHESIS: Where do peer critiques agree or disagree, and which mechanistic hypothesis is best supported by the data & diagnostics?
2. FINAL CONSENSUS EQUATION BLUEPRINT: Exact mathematical form, parameter placement (<= 10 params), and numerical safety guards for final implementation."""
