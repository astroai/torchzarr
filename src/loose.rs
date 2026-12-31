//! What Python writes as JSON although it is none: numbers such as `NaN`, and halves of letters as `"\udc80"`, which stand
//! for bytes that are no text. Python reads them as well, so many stores have them in their attributes, and nobody has to
//! know them to read the values.
//!
//! In the memory, a text stands for each of them, with a sign that is only for the inside of programs.

/// Behind this comes the name of a number.
pub const NUMBER: char = '\u{fdd0}';
/// Behind this come the 4 digits of half a letter.
pub const HALF: char = '\u{fdd1}';
pub const NUMBERS: [&str; 3] = ["NaN", "Infinity", "-Infinity"];

/// The same as JSON.
pub fn plain(bytes: Vec<u8>) -> Vec<u8> {
    // Most have nothing of that, and then this is quick.
    let has_any = |text: &str| ["NaN", "Infinity", "\\ud", "\\uD"].iter().any(|some| text.contains(some));
    if !str::from_utf8(&bytes).is_ok_and(has_any) {
        return bytes;
    }
    let (mut made, mut rest, mut is_text) = (Vec::with_capacity(bytes.len()), &bytes[..], false);
    while let Some(&byte) = rest.first() {
        let mut count = 1;
        if !is_text && let Some(name) = NUMBERS.iter().find(|name| rest.starts_with(name.as_bytes())) {
            made.extend(format!("\"{NUMBER}{name}\"").bytes());
            rest = &rest[name.len()..];
            continue;
        }
        if is_text && byte == b'\\' {
            count = match (unit(rest), rest.get(6..).and_then(unit)) {
                (Some(0xd800..0xdc00), Some(0xdc00..0xe000)) => 12,
                (Some(half @ 0xd800..0xe000), _) => {
                    made.extend(format!("{HALF}{half:04x}").bytes());
                    rest = &rest[6..];
                    continue;
                }
                _ => 2.min(rest.len()),
            };
        }
        is_text ^= byte == b'"';
        made.extend(&rest[..count]);
        rest = &rest[count..];
    }
    made
}

/// The number in `\ud83d`, if the text begins with something like that.
fn unit(text: &[u8]) -> Option<u32> {
    let digits = str::from_utf8(text.strip_prefix(b"\\u")?.get(..4)?).ok()?;
    u32::from_str_radix(digits, 16).ok()
}

/// The opposite of [`plain`], for a file.
pub fn python(mut text: String) -> String {
    for name in NUMBERS {
        text = text.replace(&format!("\"{NUMBER}{name}\""), name);
    }
    let mut parts = text.split(HALF);
    let mut made = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        match half(part) {
            Some(_) => made.push_str("\\u"),
            None => made.push(HALF),
        }
        made.push_str(part);
    }
    made
}

/// The half of a letter whose digits this text begins with.
pub fn half(text: &str) -> Option<u32> {
    let half = u32::from_str_radix(text.get(..4)?, 16).ok()?;
    (0xd800..0xe000).contains(&half).then_some(half)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_that_only_looks_like_it() {
        let text = format!("{HALF}, {HALF}00e9, {HALF}é, {NUMBER}, {NUMBER}NaN");
        assert_eq!(python(text.clone()), text);
    }

    #[test]
    fn what_python_writes() {
        for (text, expected) in [
            (r#"{"NaN": [NaN, -Infinity,Infinity]}"#, r#"{"NaN": ["$NaN", "$-Infinity","$Infinity"]}"#),
            (r#"["\"NaN", "\\", NaN, "a NaN"]"#, r#"["\"NaN", "\\", "$NaN", "a NaN"]"#),
            (r#"["\ud83d\ude00\uDCE2", "\\ud83d", "\ud83d"]"#, r#"["\ud83d\ude00%dce2", "\\ud83d", "%d83d"]"#),
            (r#"{"\udc80": "\ud83d\ud83d\ude00"}"#, r#"{"%dc80": "%d83d\ud83d\ude00"}"#),
        ] {
            let made = String::from_utf8(plain(text.into())).unwrap();
            assert_eq!(made, expected.replace('$', "\u{fdd0}").replace('%', "\u{fdd1}"));
            assert!(serde_json::from_str::<serde_json::Value>(&made).is_ok());
            assert_eq!(python(made).to_lowercase(), text.to_lowercase());
        }
        // Nothing of this is JSON, whatever stands for it.
        for text in ["\"\\", "NaN\"\\u", "\"\\ud8", "\"NaN\\ud83d\\", "\"\\ud83d\\u+123", "Na", "\"\\u\u{e9}\u{e9}NaN"]
        {
            assert!(serde_json::from_slice::<serde_json::Value>(&plain(text.into())).is_err());
        }
    }
}
