use oxide_conservation::*;

#[test]
fn a_nan_result_raises_the_alert() {
    let mut budget = ConservationBudget::new(1.0);
    budget.record(&VerificationResult::check(
        ConservationLaw::Energy,
        1.0,
        f64::NAN,
        0.1,
    ));
    assert!(budget.check_alert().is_some());
}

#[test]
fn an_infinite_change_is_not_approximate() {
    let r = VerificationResult::check(ConservationLaw::Mass, 1.0, f64::INFINITY, f64::INFINITY);
    assert_eq!(r.verdict, Ternary::Violated);
}
