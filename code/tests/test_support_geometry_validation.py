"""Check fixed generator, observable scoring and tied-optimum evaluation."""

from run_support_geometry_validation import evaluate_methods, exact_candidates, generate_case


def test_deterministic_generation_and_complete_candidates() -> None:
    """The same seed gives identical observations; every hard injection is retained."""
    obs, truth = generate_case(17, "clean")
    assert (obs, truth) == generate_case(17, "clean")
    rows, checks = exact_candidates(obs)
    assert len(rows) == 600 and checks == 210
    scored = evaluate_methods(rows, truth, ["induced_common"])[0]
    assert scored["true_feasible"] == 1


def test_bridge_is_preserved_as_domain_failure() -> None:
    """Truth is excluded from connected methods, but not unrestricted baselines."""
    obs, truth = generate_case(31, "unmatched_bridge")
    rows, _ = exact_candidates(obs)
    result = evaluate_methods(rows, truth, ["induced_common", "fixed_fgw_unrestricted"])
    assert result[0]["true_feasible"] == 0 and result[1]["true_feasible"] == 1


def test_symmetric_truth_does_not_become_unique() -> None:
    """All geometrically indistinguishable identities remain explicit optimal ties."""
    obs, truth = generate_case(47, "symmetry")
    rows, _ = exact_candidates(obs)
    result = evaluate_methods(rows, truth, ["induced_common", "signature_common"])
    assert all(r["ties"] >= 8 and r["unique_true"] == 0 and r["true_optimal"] == 1 for r in result)
