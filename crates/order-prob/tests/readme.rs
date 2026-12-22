use order_prob::{implied_proportional, Harville};

#[test]
fn readme_example() {
    let odds = [2.0, 3.0, 4.0, 8.0];
    let implied = implied_proportional(&odds).unwrap();
    assert!((implied.overround - 1.208333).abs() < 1e-6);

    let harville = Harville::new(&implied.probabilities).unwrap();
    assert!((harville.exact_pair(0, 1).unwrap() - 0.194726).abs() < 1e-6);
    assert!((harville.top3(0).unwrap() - 0.925754).abs() < 1e-6);
    assert!((harville.wide(0, 1).unwrap() - 0.774210).abs() < 1e-6);
}
