//! The errors of bolide-base, with less to write.

/// The bytes of a file contradict each other.
macro_rules! damaged {
    ($($text:tt)*) => { bolide_base::Error::File(format!($($text)*)) };
}

/// The file is fine, but nobody has taught us this part of it.
macro_rules! unsupported {
    ($($text:tt)*) => { bolide_base::Error::Unsupported(format!($($text)*)) };
}

/// The caller asked for something that cannot be.
macro_rules! argument {
    ($($text:tt)*) => { bolide_base::Error::Argument(format!($($text)*)) };
}

pub(crate) use {argument, damaged, unsupported};
