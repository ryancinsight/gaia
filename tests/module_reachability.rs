//! Regression gate for source-module reachability.

use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

#[test]
fn every_source_module_is_reachable_from_a_crate_root() {
    let source_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let reachable = match crate_roots(&source_root).and_then(reachable_modules) {
        Ok(reachable) => reachable,
        Err(error) => panic!("module reachability scan failed: {error}"),
    };
    let mut source_files = BTreeSet::new();
    if let Err(error) = collect_rust_files(&source_root, &mut source_files) {
        panic!("source enumeration failed: {error}");
    }

    let orphans: Vec<_> = source_files.difference(&reachable).collect();
    assert!(
        orphans.is_empty(),
        "unreachable Rust source files: {}",
        orphans
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
}

/// GAIA-006: Cargo declares the example roots. Each Rust file must be
/// a root or reachable from one, including shared test modules.
#[test]
fn every_example_file_is_reachable_from_a_declared_target() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = fs::read_to_string(dir.join("Cargo.toml")).expect("read manifest");
    assert!(manifest
        .lines()
        .any(|line| line.trim() == "autoexamples = false"));
    let output = std::process::Command::new(env!("CARGO"))
        .current_dir(dir)
        .args([
            "metadata",
            "--locked",
            "--offline",
            "--no-deps",
            "--format-version",
            "1",
        ])
        .output()
        .expect("read Cargo targets");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("Cargo metadata");
    let package = metadata["packages"]
        .as_array()
        .expect("packages")
        .iter()
        .find(|pkg| pkg["name"] == env!("CARGO_PKG_NAME"))
        .expect("mesh package");
    let roots = package["targets"]
        .as_array()
        .expect("targets")
        .iter()
        .filter(|target| target["kind"][0] == "example")
        .map(|target| PathBuf::from(target["src_path"].as_str().expect("example path")))
        .collect();
    // Cargo may spell the same checkout with a different symlink prefix.
    let package_dir = Path::new(package["manifest_path"].as_str().expect("manifest path"))
        .parent()
        .expect("package directory");
    verify_examples(&package_dir.join("examples"), roots).expect("complete example graph");
}

fn verify_examples(directory: &Path, roots: Vec<PathBuf>) -> Result<(), String> {
    let mut files = BTreeSet::new();
    collect_rust_files(directory, &mut files)?;
    if roots.is_empty() || roots.iter().any(|path| !files.contains(path)) {
        return Err("missing example root".into());
    }
    let reachable = reachable_modules(roots)?;
    let orphans: Vec<_> = files.difference(&reachable).collect();
    if !orphans.is_empty() {
        return Err(format!("unreachable example sources: {orphans:?}"));
    }
    Ok(())
}

fn reachable_modules(roots: Vec<PathBuf>) -> Result<BTreeSet<PathBuf>, String> {
    let mut reachable = BTreeSet::new();
    let mut pending: VecDeque<_> = roots.into_iter().map(|path| (path, true)).collect();

    while let Some((module_file, is_root)) = pending.pop_front() {
        if !reachable.insert(module_file.clone()) {
            continue;
        }

        let source = fs::read_to_string(&module_file)
            .map_err(|error| format!("{}: {error}", module_file.display()))?;
        for declaration in module_declarations(&source)
            .map_err(|error| format!("{}: {error}", module_file.display()))?
        {
            let child = resolve_module(&module_file, declaration, is_root)?;
            pending.push_back((child, false));
        }
    }

    Ok(reachable)
}

fn crate_roots(source_root: &Path) -> Result<Vec<PathBuf>, String> {
    let mut roots = Vec::new();
    for entry in
        fs::read_dir(source_root).map_err(|error| format!("{}: {error}", source_root.display()))?
    {
        let entry = entry.map_err(|error| format!("{}: {error}", source_root.display()))?;
        let path = entry.path();
        if path.is_file()
            && path
                .file_name()
                .is_some_and(|name| name == "lib.rs" || name == "main.rs")
        {
            roots.push(path);
        }
    }
    let bin_directory = source_root.join("bin");
    if bin_directory.is_dir() {
        for entry in fs::read_dir(&bin_directory)
            .map_err(|error| format!("{}: {error}", bin_directory.display()))?
        {
            let entry = entry.map_err(|error| format!("{}: {error}", bin_directory.display()))?;
            let path = entry.path();
            if path.is_file() && path.extension().is_some_and(|extension| extension == "rs") {
                roots.push(path);
            }
        }
    }
    roots.sort();
    Ok(roots)
}

fn collect_rust_files(path: &Path, files: &mut BTreeSet<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(path).map_err(|error| format!("{}: {error}", path.display()))? {
        let entry = entry.map_err(|error| format!("{}: {error}", path.display()))?;
        let child = entry.path();
        if child.is_dir() {
            collect_rust_files(&child, files)?;
        } else if child.extension().is_some_and(|extension| extension == "rs") {
            files.insert(child);
        }
    }
    Ok(())
}

#[derive(Debug)]
struct ModuleDeclaration {
    name: String,
    path: Option<PathBuf>,
}

/// Read real external module declarations. Comments and string literals
/// containing the text of a declaration must never hide an orphan.
fn module_declarations(source: &str) -> syn::Result<Vec<ModuleDeclaration>> {
    let mut declarations = Vec::new();
    for item in syn::parse_file(source)?.items {
        let syn::Item::Mod(module) = item else {
            continue;
        };
        if module.content.is_some() {
            continue;
        }
        let mut path = None;
        for attr in &module.attrs {
            if attr.path().is_ident("path") {
                let value = &attr.meta.require_name_value()?.value;
                if let syn::Expr::Lit(syn::ExprLit {
                    lit: syn::Lit::Str(s),
                    ..
                }) = value
                {
                    path = Some(PathBuf::from(s.value()));
                }
            }
        }
        declarations.push(ModuleDeclaration {
            name: module.ident.to_string(),
            path,
        });
    }
    Ok(declarations)
}

fn resolve_module(
    parent: &Path,
    declaration: ModuleDeclaration,
    is_crate_root: bool,
) -> Result<PathBuf, String> {
    let parent_directory = parent
        .parent()
        .ok_or_else(|| format!("module has no parent: {}", parent.display()))?;
    let module_directory =
        if is_crate_root || parent.file_name().is_some_and(|name| name == "mod.rs") {
            parent_directory.to_owned()
        } else {
            parent_directory.join(
                parent
                    .file_stem()
                    .ok_or_else(|| format!("module has no stem: {}", parent.display()))?,
            )
        };
    let candidate = declaration.path.map_or_else(
        || module_directory.join(&declaration.name),
        |path| parent_directory.join(path),
    );
    let candidates = if candidate.extension().is_some() {
        vec![candidate]
    } else {
        vec![candidate.with_extension("rs"), candidate.join("mod.rs")]
    };
    candidates
        .into_iter()
        .find(|path| path.is_file())
        .ok_or_else(|| {
            format!(
                "module `{}` declared by {} has no source file",
                declaration.name,
                parent.display()
            )
        })
}

#[test]
fn shared_modules_do_not_hide_missing_or_orphaned_files() {
    let _guard = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = tracing::info_span!("arrange").entered();
    let tmp = tempfile::tempdir().expect("private example tree");
    let dir = tmp.path();
    let roots = vec![dir.join("one.rs"), dir.join("two.rs")];
    let shared = dir.join("shared");
    fs::create_dir(&shared).expect("module directory");
    for root in &roots {
        fs::write(root, "mod shared;\n// mod orphan;\nfn main() {}").expect("application");
    }
    fs::write(shared.join("mod.rs"), "mod child;").expect("module");
    fs::write(shared.join("child.rs"), "pub const WIDTH: usize = 4;").expect("child");
    drop(arrange);
    let check = || tracing::info_span!("act").in_scope(|| verify_examples(dir, roots.clone()));
    let complete = check();
    fs::write(dir.join("orphan.rs"), "fn main() {}").expect("orphan");
    let orphan = check();
    fs::remove_file(shared.join("child.rs")).expect("remove child");
    let missing_module = check();
    fs::remove_file(&roots[0]).expect("remove target");
    let missing_root = check();
    tracing::info_span!("assert").in_scope(|| {
        complete.expect("shared nested module is reachable");
        assert!(orphan.expect_err("orphan").contains("orphan.rs"));
        assert!(missing_module.expect_err("child").contains("child"));
        assert!(missing_root
            .expect_err("target")
            .contains("missing example root"));
    });
}
