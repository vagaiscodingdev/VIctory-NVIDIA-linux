use std::cell::RefCell;
use std::collections::HashMap;
use std::env::VarError;
use std::ffi::OsString;

thread_local! {
    static SEEN: RefCell<HashMap<&'static str, Option<OsString>>> = RefCell::new(HashMap::new());
}

pub(crate) fn var_os(name: &'static str) -> Option<OsString> {
    SEEN.with(|seen| {
        seen.borrow_mut()
            .entry(name)
            .or_insert_with(|| std::env::var_os(name))
            .clone()
    })
}

pub(crate) fn var(name: &'static str) -> Result<String, VarError> {
    match var_os(name) {
        Some(v) => v.into_string().map_err(VarError::NotUnicode),
        None => Err(VarError::NotPresent),
    }
}
