//! Both applications own their process allocator. The library leaves the
//! choice to its embedding application, including foreign library callers.
//! This covers standard collections and third-party Rust allocations using
//! the global allocator. OS mappings and foreign handles keep their own drop.
#[global_allocator]
static HOST: mnemosyne::Mnemosyne = mnemosyne::Mnemosyne;

#[cfg(test)]
mod tests;
