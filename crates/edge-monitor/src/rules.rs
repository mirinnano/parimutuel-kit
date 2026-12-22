use crate::Error;
use std::collections::VecDeque;

/// State of one rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleState {
    /// Fewer than `window` values so far.
    Collecting,
    Ok,
    /// The limit was reached.
    Alarm,
}

/// How serious a rule's alarm is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Caution,
    Stop,
}

/// Result of [`Monitor::status`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// No rule can decide yet, or the monitor has no rules.
    Collecting,
    Ok,
    Caution,
    Stop,
}

/// Alarms when the mean of the last `window` values is at or above `limit`.
#[derive(Debug, Clone)]
pub struct RollingMean {
    window: usize,
    limit: f64,
    values: VecDeque<f64>,
}

impl RollingMean {
    /// `window` must be at least 1 and `limit` must be finite.
    pub fn new(window: usize, limit: f64) -> Result<Self, Error> {
        check_window(window)?;
        check_limit(limit)?;
        Ok(Self {
            window,
            limit,
            values: VecDeque::new(),
        })
    }

    /// Adds a value and drops the oldest one beyond `window`. Rejects non-finite values.
    pub fn push(&mut self, value: f64) -> Result<(), Error> {
        if !value.is_finite() {
            return Err(Error::NonFiniteValue);
        }
        self.values.push_back(value);
        if self.values.len() > self.window {
            self.values.pop_front();
        }
        Ok(())
    }

    /// Mean of the last `window` values, or `None` until that many exist.
    pub fn mean(&self) -> Option<f64> {
        (self.values.len() == self.window)
            .then(|| self.values.iter().sum::<f64>() / self.window as f64)
    }

    pub fn state(&self) -> RuleState {
        match self.mean() {
            None => RuleState::Collecting,
            Some(m) if m >= self.limit => RuleState::Alarm,
            Some(_) => RuleState::Ok,
        }
    }
}

/// Alarms when total returned divided by total staked over the last `window` bets is below `limit`.
#[derive(Debug, Clone)]
pub struct RollingReturn {
    window: usize,
    limit: f64,
    bets: VecDeque<(f64, f64)>,
}

impl RollingReturn {
    /// `window` must be at least 1 and `limit` must be finite.
    pub fn new(window: usize, limit: f64) -> Result<Self, Error> {
        check_window(window)?;
        check_limit(limit)?;
        Ok(Self {
            window,
            limit,
            bets: VecDeque::new(),
        })
    }

    /// Adds one bet: `returned` is 0 or more, `staked` is positive. Both in the same unit.
    pub fn push(&mut self, returned: f64, staked: f64) -> Result<(), Error> {
        check_bet(returned, staked)?;
        self.bets.push_back((returned, staked));
        if self.bets.len() > self.window {
            self.bets.pop_front();
        }
        Ok(())
    }

    /// Sum of returns over sum of stakes for the last `window` bets, or `None` until full.
    pub fn ratio(&self) -> Option<f64> {
        if self.bets.len() != self.window {
            return None;
        }
        let (returned, staked) = self
            .bets
            .iter()
            .fold((0.0, 0.0), |(r, s), (x, y)| (r + x, s + y));
        Some(returned / staked)
    }

    pub fn state(&self) -> RuleState {
        match self.ratio() {
            None => RuleState::Collecting,
            Some(r) if r < self.limit => RuleState::Alarm,
            Some(_) => RuleState::Ok,
        }
    }
}

#[derive(Debug, Clone)]
enum Rule {
    Mean(RollingMean),
    Return(RollingReturn),
}

impl Rule {
    fn state(&self) -> RuleState {
        match self {
            Rule::Mean(r) => r.state(),
            Rule::Return(r) => r.state(),
        }
    }
}

/// A set of severity-tagged rules.
///
/// `status` is `Collecting` only when every rule is still collecting. Otherwise an alarmed
/// `Stop` rule gives `Stop`, an alarmed `Caution` rule gives `Caution`, and anything else is `Ok`.
/// Rules that are still collecting do not block the decision of the others.
#[derive(Debug, Clone, Default)]
pub struct Monitor {
    rules: Vec<(Severity, Rule)>,
}

impl Monitor {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_mean(mut self, severity: Severity, rule: RollingMean) -> Self {
        self.rules.push((severity, Rule::Mean(rule)));
        self
    }

    pub fn with_return(mut self, severity: Severity, rule: RollingReturn) -> Self {
        self.rules.push((severity, Rule::Return(rule)));
        self
    }

    /// Feeds a value to every mean rule. Return rules are not changed.
    pub fn push_value(&mut self, value: f64) -> Result<(), Error> {
        if !value.is_finite() {
            return Err(Error::NonFiniteValue);
        }
        for (_, rule) in &mut self.rules {
            if let Rule::Mean(r) = rule {
                r.push(value)?;
            }
        }
        Ok(())
    }

    /// Feeds one bet to every return rule. Mean rules are not changed.
    pub fn push_bet(&mut self, returned: f64, staked: f64) -> Result<(), Error> {
        check_bet(returned, staked)?;
        for (_, rule) in &mut self.rules {
            if let Rule::Return(r) = rule {
                r.push(returned, staked)?;
            }
        }
        Ok(())
    }

    pub fn states(&self) -> Vec<(Severity, RuleState)> {
        self.rules
            .iter()
            .map(|(sev, rule)| (*sev, rule.state()))
            .collect()
    }

    pub fn status(&self) -> Status {
        let states = self.states();
        if states.iter().all(|(_, st)| *st == RuleState::Collecting) {
            return Status::Collecting;
        }
        let alarmed = |wanted: Severity| {
            states
                .iter()
                .any(|(sev, st)| *sev == wanted && *st == RuleState::Alarm)
        };
        if alarmed(Severity::Stop) {
            Status::Stop
        } else if alarmed(Severity::Caution) {
            Status::Caution
        } else {
            Status::Ok
        }
    }
}

pub(crate) fn check_window(window: usize) -> Result<(), Error> {
    if window == 0 {
        return Err(Error::InvalidParameter {
            name: "window",
            reason: "must be at least 1",
        });
    }
    Ok(())
}

pub(crate) fn check_limit(limit: f64) -> Result<(), Error> {
    if !limit.is_finite() {
        return Err(Error::InvalidParameter {
            name: "limit",
            reason: "must be finite",
        });
    }
    Ok(())
}

pub(crate) fn check_bet(returned: f64, staked: f64) -> Result<(), Error> {
    if !returned.is_finite() || returned < 0.0 {
        return Err(Error::InvalidParameter {
            name: "returned",
            reason: "must be finite and 0 or more",
        });
    }
    if !staked.is_finite() || staked <= 0.0 {
        return Err(Error::InvalidParameter {
            name: "staked",
            reason: "must be finite and positive",
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_rule(window: usize, limit: f64) -> RollingMean {
        RollingMean::new(window, limit).unwrap()
    }

    #[test]
    fn mean_is_collecting_at_n_minus_one_values() {
        let mut r = mean_rule(3, 0.0);
        r.push(1.0).unwrap();
        r.push(1.0).unwrap();
        assert_eq!(r.state(), RuleState::Collecting);
        r.push(1.0).unwrap();
        assert_eq!(r.state(), RuleState::Alarm);
    }

    #[test]
    fn mean_alarms_at_exactly_the_limit() {
        let mut at = mean_rule(2, 0.5);
        at.push(0.25).unwrap();
        at.push(0.75).unwrap();
        assert_eq!(at.mean(), Some(0.5));
        assert_eq!(at.state(), RuleState::Alarm);

        let mut below = mean_rule(2, 0.5);
        below.push(0.25).unwrap();
        below.push(0.74).unwrap();
        assert_eq!(below.state(), RuleState::Ok);
    }

    #[test]
    fn old_good_values_do_not_hide_recent_bad_ones() {
        let mut r = mean_rule(300, 0.0);
        for _ in 0..1000 {
            r.push(-0.5).unwrap();
        }
        // 150 bad values and 150 old good ones: the window mean is still negative.
        for _ in 0..150 {
            r.push(0.01).unwrap();
        }
        assert_eq!(r.state(), RuleState::Ok);
        // 300 bad values fill the window, so the old good ones are gone.
        for _ in 0..150 {
            r.push(0.01).unwrap();
        }
        assert_eq!(r.state(), RuleState::Alarm);
    }

    #[test]
    fn mean_rejects_bad_parameters_and_values() {
        assert!(matches!(
            RollingMean::new(0, 0.0),
            Err(Error::InvalidParameter { name: "window", .. })
        ));
        assert!(matches!(
            RollingMean::new(3, f64::NAN),
            Err(Error::InvalidParameter { name: "limit", .. })
        ));
        let mut r = mean_rule(3, 0.0);
        assert_eq!(r.push(f64::NAN), Err(Error::NonFiniteValue));
        assert_eq!(r.push(f64::INFINITY), Err(Error::NonFiniteValue));
    }

    #[test]
    fn return_weights_by_stake() {
        // Mean of per-bet ratios would be 1.5; the stake-weighted ratio is 300 / 1100.
        let mut r = RollingReturn::new(2, 1.0).unwrap();
        r.push(0.0, 1000.0).unwrap();
        r.push(300.0, 100.0).unwrap();
        assert!((r.ratio().unwrap() - 300.0 / 1100.0).abs() < 1e-12);
        assert_eq!(r.state(), RuleState::Alarm);
    }

    #[test]
    fn return_is_strictly_below_the_limit_to_alarm() {
        let mut r = RollingReturn::new(2, 0.85).unwrap();
        r.push(85.0, 100.0).unwrap();
        assert_eq!(r.state(), RuleState::Collecting);
        r.push(85.0, 100.0).unwrap();
        assert_eq!(r.ratio(), Some(0.85));
        assert_eq!(r.state(), RuleState::Ok);

        let mut low = RollingReturn::new(2, 0.85).unwrap();
        low.push(84.0, 100.0).unwrap();
        low.push(85.0, 100.0).unwrap();
        assert_eq!(low.state(), RuleState::Alarm);
    }

    #[test]
    fn return_rejects_bad_bets() {
        let mut r = RollingReturn::new(2, 0.5).unwrap();
        assert!(matches!(
            r.push(1.0, 0.0),
            Err(Error::InvalidParameter { name: "staked", .. })
        ));
        assert!(matches!(
            r.push(-1.0, 1.0),
            Err(Error::InvalidParameter {
                name: "returned",
                ..
            })
        ));
        assert!(matches!(
            r.push(f64::NAN, 1.0),
            Err(Error::InvalidParameter {
                name: "returned",
                ..
            })
        ));
    }

    #[test]
    fn monitor_reports_the_severity_of_the_alarm() {
        let mut m = Monitor::new()
            .with_mean(Severity::Caution, mean_rule(3, 0.0))
            .with_mean(Severity::Stop, mean_rule(5, 0.0));
        assert_eq!(m.status(), Status::Collecting);
        for _ in 0..3 {
            m.push_value(1.0).unwrap();
        }
        assert_eq!(
            m.states(),
            vec![
                (Severity::Caution, RuleState::Alarm),
                (Severity::Stop, RuleState::Collecting)
            ]
        );
        assert_eq!(m.status(), Status::Caution);
        m.push_value(1.0).unwrap();
        m.push_value(1.0).unwrap();
        assert_eq!(m.status(), Status::Stop);
    }

    #[test]
    fn monitor_is_ok_when_some_rule_is_ready_and_none_alarm() {
        let mut m = Monitor::new()
            .with_mean(Severity::Caution, mean_rule(2, 0.0))
            .with_mean(Severity::Stop, mean_rule(4, 0.0));
        m.push_value(-1.0).unwrap();
        m.push_value(-1.0).unwrap();
        assert_eq!(m.status(), Status::Ok);
    }

    #[test]
    fn monitor_routes_values_and_bets_to_matching_rules_only() {
        let mut m = Monitor::new().with_return(Severity::Stop, RollingReturn::new(1, 0.9).unwrap());
        m.push_value(5.0).unwrap();
        assert_eq!(m.states(), vec![(Severity::Stop, RuleState::Collecting)]);
        m.push_bet(10.0, 100.0).unwrap();
        assert_eq!(m.status(), Status::Stop);
    }

    #[test]
    fn monitor_rejects_non_finite_values_without_touching_rules() {
        let mut m = Monitor::new().with_mean(Severity::Caution, mean_rule(2, 0.0));
        assert_eq!(m.push_value(f64::NAN), Err(Error::NonFiniteValue));
        m.push_value(1.0).unwrap();
        assert_eq!(m.states(), vec![(Severity::Caution, RuleState::Collecting)]);
    }
}
