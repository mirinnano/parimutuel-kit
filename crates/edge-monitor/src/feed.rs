use crate::rules::{check_window, RuleState};
use crate::Error;
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;

/// Compares two snapshots of `id -> value` taken at different times.
///
/// Returns `Ok(true)` when every id present in both snapshots has the same value, and
/// `Ok(false)` when at least one of them changed. Ids that appear in only one snapshot are ignored.
/// Errors with `TooFewShared` when fewer than `min_shared` ids are in both, so an empty
/// comparison is never reported as frozen. `min_shared` must be at least 1.
pub fn is_frozen<K: Eq + Hash>(
    before: &HashMap<K, f64>,
    after: &HashMap<K, f64>,
    min_shared: usize,
) -> Result<bool, Error> {
    if min_shared == 0 {
        return Err(Error::InvalidParameter {
            name: "min_shared",
            reason: "must be at least 1",
        });
    }
    if before
        .values()
        .chain(after.values())
        .any(|v| !v.is_finite())
    {
        return Err(Error::NonFiniteValue);
    }
    let mut shared = 0;
    let mut moved = false;
    for (id, old) in before {
        if let Some(new) = after.get(id) {
            shared += 1;
            moved |= new != old;
        }
    }
    if shared < min_shared {
        return Err(Error::TooFewShared {
            shared,
            required: min_shared,
        });
    }
    Ok(!moved)
}

/// Alarms when at least `k` of the last `n` observations were frozen.
#[derive(Debug, Clone)]
pub struct FrozenWindow {
    k: usize,
    n: usize,
    recent: VecDeque<bool>,
}

impl FrozenWindow {
    /// Requires `1 <= k <= n`.
    pub fn new(k: usize, n: usize) -> Result<Self, Error> {
        check_window(n)?;
        if k == 0 || k > n {
            return Err(Error::InvalidParameter {
                name: "k",
                reason: "must satisfy 1 <= k <= n",
            });
        }
        Ok(Self {
            k,
            n,
            recent: VecDeque::new(),
        })
    }

    /// Records one observation, dropping the oldest once `n` are held.
    pub fn push(&mut self, frozen: bool) {
        self.recent.push_back(frozen);
        if self.recent.len() > self.n {
            self.recent.pop_front();
        }
    }

    /// Compares two snapshots with [`is_frozen`] and records the result. Errors leave the window unchanged.
    pub fn observe<K: Eq + Hash>(
        &mut self,
        before: &HashMap<K, f64>,
        after: &HashMap<K, f64>,
        min_shared: usize,
    ) -> Result<(), Error> {
        let frozen = is_frozen(before, after, min_shared)?;
        self.push(frozen);
        Ok(())
    }

    pub fn state(&self) -> RuleState {
        if self.recent.len() < self.n {
            return RuleState::Collecting;
        }
        let frozen = self.recent.iter().filter(|f| **f).count();
        if frozen >= self.k {
            RuleState::Alarm
        } else {
            RuleState::Ok
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(pairs: &[(&'static str, f64)]) -> HashMap<&'static str, f64> {
        pairs.iter().copied().collect()
    }

    #[test]
    fn identical_snapshots_are_frozen() {
        let a = snap(&[("x", 1.0), ("y", 2.0)]);
        assert_eq!(is_frozen(&a, &a, 1), Ok(true));
    }

    #[test]
    fn one_changed_shared_id_means_moving() {
        let before = snap(&[("x", 1.0), ("y", 2.0)]);
        let after = snap(&[("x", 1.0), ("y", 2.5)]);
        assert_eq!(is_frozen(&before, &after, 1), Ok(false));
    }

    #[test]
    fn ids_present_in_only_one_snapshot_are_ignored() {
        let before = snap(&[("x", 1.0), ("gone", 9.0)]);
        let after = snap(&[("x", 1.0), ("new", 7.0)]);
        assert_eq!(is_frozen(&before, &after, 1), Ok(true));
    }

    #[test]
    fn too_few_shared_ids_is_an_error_not_frozen() {
        let before = snap(&[("x", 1.0)]);
        let after = snap(&[("y", 1.0)]);
        assert_eq!(
            is_frozen(&before, &after, 1),
            Err(Error::TooFewShared {
                shared: 0,
                required: 1
            })
        );
        let both = snap(&[("x", 1.0), ("y", 2.0)]);
        assert_eq!(
            is_frozen(&both, &both, 3),
            Err(Error::TooFewShared {
                shared: 2,
                required: 3
            })
        );
    }

    #[test]
    fn zero_min_shared_and_non_finite_values_are_errors() {
        let a = snap(&[("x", 1.0)]);
        assert!(matches!(
            is_frozen(&a, &a, 0),
            Err(Error::InvalidParameter {
                name: "min_shared",
                ..
            })
        ));
        let bad = snap(&[("x", f64::NAN)]);
        assert_eq!(is_frozen(&bad, &a, 1), Err(Error::NonFiniteValue));
    }

    #[test]
    fn window_collects_then_alarms_at_k_of_n() {
        let mut w = FrozenWindow::new(2, 3).unwrap();
        w.push(true);
        w.push(false);
        assert_eq!(w.state(), RuleState::Collecting);
        w.push(true);
        assert_eq!(w.state(), RuleState::Alarm);
    }

    #[test]
    fn window_forgets_old_frozen_observations() {
        let mut w = FrozenWindow::new(2, 3).unwrap();
        for _ in 0..3 {
            w.push(true);
        }
        for _ in 0..3 {
            w.push(false);
        }
        assert_eq!(w.state(), RuleState::Ok);
    }

    #[test]
    fn observe_records_frozen_and_keeps_window_on_error() {
        let mut w = FrozenWindow::new(1, 1).unwrap();
        let a = snap(&[("x", 1.0)]);
        assert!(w.observe(&a, &snap(&[("z", 0.0)]), 1).is_err());
        assert_eq!(w.state(), RuleState::Collecting);
        w.observe(&a, &a, 1).unwrap();
        assert_eq!(w.state(), RuleState::Alarm);
    }

    #[test]
    fn window_rejects_bad_parameters() {
        assert!(FrozenWindow::new(0, 3).is_err());
        assert!(FrozenWindow::new(4, 3).is_err());
        assert!(FrozenWindow::new(1, 0).is_err());
    }
}
