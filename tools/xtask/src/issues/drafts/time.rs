use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::TaskError;

const SECONDS_PER_DAY: i64 = 86_400;
const SECONDS_PER_HOUR: i64 = 3_600;
const SECONDS_PER_MINUTE: i64 = 60;

pub(super) fn now_utc() -> Result<String, TaskError> {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| TaskError::Issue(format!("系统时钟早于 Unix 纪元：{error}")))?;
    let seconds = i64::try_from(duration.as_secs())
        .map_err(|_| TaskError::Issue("系统时间戳超出支持范围".into()))?;
    format_unix_seconds(seconds)
}

pub(super) fn format_unix_seconds(seconds: i64) -> Result<String, TaskError> {
    let days = seconds.div_euclid(SECONDS_PER_DAY);
    let time_of_day = seconds.rem_euclid(SECONDS_PER_DAY);
    let hour = time_of_day / SECONDS_PER_HOUR;
    let minute = (time_of_day % SECONDS_PER_HOUR) / SECONDS_PER_MINUTE;
    let second = time_of_day % SECONDS_PER_MINUTE;
    let (year, month, day) = civil_from_days(days);
    if !(1970..=9999).contains(&year) {
        return Err(TaskError::Issue(format!("时间戳年份超出范围：{year}")));
    }
    Ok(format!(
        "{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z"
    ))
}

pub(super) fn validate_utc(value: &str, field: &str) -> Result<(), TaskError> {
    let bytes = value.as_bytes();
    if bytes.len() != 20
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || bytes[10] != b'T'
        || bytes[13] != b':'
        || bytes[16] != b':'
        || bytes[19] != b'Z'
    {
        return Err(TaskError::Issue(format!(
            "{field} 必须为 UTC RFC3339 秒级格式（YYYY-MM-DDTHH:MM:SSZ）：{value}"
        )));
    }
    let year = parse_digits(&value[0..4], field, value)?;
    let month = parse_digits(&value[5..7], field, value)?;
    let day = parse_digits(&value[8..10], field, value)?;
    let hour = parse_digits(&value[11..13], field, value)?;
    let minute = parse_digits(&value[14..16], field, value)?;
    let second = parse_digits(&value[17..19], field, value)?;
    if !(1970..=9999).contains(&year)
        || !(1..=12).contains(&month)
        || day < 1
        || day > days_in_month(year, month)
        || hour > 23
        || minute > 59
        || second > 59
    {
        return Err(TaskError::Issue(format!(
            "{field} 日期或时间超出合法范围：{value}"
        )));
    }
    Ok(())
}

pub(super) fn display_minute(timestamp: &str) -> String {
    format!("{} {} UTC", &timestamp[0..10], &timestamp[11..16])
}

pub(super) fn display_second(timestamp: &str) -> String {
    format!("{} {} UTC", &timestamp[0..10], &timestamp[11..19])
}

fn parse_digits(slice: &str, field: &str, whole: &str) -> Result<u32, TaskError> {
    if !slice.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(TaskError::Issue(format!(
            "{field} 必须为 UTC RFC3339 秒级格式（YYYY-MM-DDTHH:MM:SSZ）：{whole}"
        )));
    }
    slice
        .parse::<u32>()
        .map_err(|_| TaskError::Issue(format!("{field} 时间数字无效：{whole}")))
}

// Howard Hinnant 的公历算法：将 Unix 纪元以来的天数转换为 (年, 月, 日)。
fn civil_from_days(days_since_epoch: i64) -> (i64, i64, i64) {
    let shifted = days_since_epoch + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let march_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * march_month + 2) / 5 + 1;
    let month = if march_month < 10 {
        march_month + 3
    } else {
        march_month - 9
    };
    if month <= 2 {
        year += 1;
    }
    (year, month, day)
}

fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if is_leap_year(year) => 29,
        2 => 28,
        _ => 0,
    }
}

fn is_leap_year(year: u32) -> bool {
    (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Unix 秒级时间戳必须准确映射为 UTC RFC3339 文本，含闰日与世纪年边界。
    #[test]
    fn formats_known_utc_timestamps_including_leap_days() {
        assert_eq!(format_unix_seconds(0).unwrap(), "1970-01-01T00:00:00Z");
        assert_eq!(
            format_unix_seconds(1_709_251_199).unwrap(),
            "2024-02-29T23:59:59Z"
        );
        assert_eq!(
            format_unix_seconds(951_782_400).unwrap(),
            "2000-02-29T00:00:00Z"
        );
        assert_eq!(
            display_minute("2026-11-26T14:40:05Z"),
            "2026-11-26 14:40 UTC"
        );
        assert_eq!(
            display_second("2026-11-26T14:40:05Z"),
            "2026-11-26 14:40:05 UTC"
        );
    }

    // 校验函数必须拒绝非法格式、非闰年二月二十九日与越界时分秒。
    #[test]
    fn rejects_invalid_utc_timestamps_and_calendar_dates() {
        assert!(validate_utc("2024-02-29T23:59:59Z", "created_at").is_ok());
        for invalid in [
            "2023-02-29T00:00:00Z",
            "2026-11-26 14:40:00Z",
            "2026-11-26T14:40:00+08:00",
            "2026-13-01T00:00:00Z",
            "2026-04-31T00:00:00Z",
            "2026-11-26T24:00:00Z",
            "1969-12-31T23:59:59Z",
        ] {
            assert!(
                validate_utc(invalid, "created_at").is_err(),
                "unexpectedly accepted {invalid}"
            );
        }
    }
}
