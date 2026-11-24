pub(super) const REMINDER_THRESHOLD: usize = 300;
pub(super) const WHITELIST_THRESHOLD: usize = 500;
pub(super) const CONFIG_PATH: &str = "rust-source-loc.toml";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Severity {
    Quiet,
    Reminder,
    WhitelistRequired,
}

pub(super) fn severity(count: usize) -> Severity {
    if count <= REMINDER_THRESHOLD {
        Severity::Quiet
    } else if count <= WHITELIST_THRESHOLD {
        Severity::Reminder
    } else {
        Severity::WhitelistRequired
    }
}
