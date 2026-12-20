//! Source policy for MICA's PyO3 adapter. This development tool is never linked
//! into the extension. It inspects syntax without executing or expanding macros.

use proc_macro2::Span;
use std::{
    env, fs, io,
    path::{Path, PathBuf},
    process::{Command, ExitCode},
};
use syn::{
    spanned::Spanned,
    visit::{self, Visit},
    BinOp, Expr,
};

const MODULES: &[&str] = &["lib", "audit", "compiler", "emu", "isa", "verifier"];
const MAX_MODULE_LINES: usize = 400;
const MAX_BODY_LINES: usize = 40;

struct Policy<'a> {
    file: &'a Path,
    root: bool,
    violations: usize,
}

impl Policy<'_> {
    fn reject(&mut self, span: Span, reason: &str) {
        let pos = span.start();
        eprintln!(
            "{}:{}:{}: {reason}",
            self.file.display(),
            pos.line,
            pos.column + 1
        );
        self.violations += 1;
    }

    fn length(&mut self, sig: &syn::Signature, block: &syn::Block) {
        let start = sig.span().start().line;
        let end = block.brace_token.span.close().end().line;
        if end + 1 - start > MAX_BODY_LINES {
            self.reject(
                sig.ident.span(),
                &format!("{} exceeds {MAX_BODY_LINES} lines", sig.ident),
            );
        }
    }
}

impl<'ast> Visit<'ast> for Policy<'_> {
    fn visit_macro(&mut self, mac: &'ast syn::Macro) {
        if mac.path.is_ident("include") {
            self.reject(
                mac.span(),
                "included source is outside the adapter module list",
            );
            return;
        }
        // Inspect expression arguments without expanding macros. Non-expression
        // grammars (such as macro_rules!) cannot be checked at this level.
        type Arguments = syn::punctuated::Punctuated<Expr, syn::Token![,]>;
        if let Ok(args) = mac.parse_body_with(Arguments::parse_terminated) {
            for arg in &args {
                self.visit_expr(arg);
            }
        }
    }

    fn visit_expr(&mut self, expr: &'ast Expr) {
        match expr {
            Expr::While(_) | Expr::ForLoop(_) | Expr::Loop(_) => {
                self.reject(expr.span(), "loop in adapter")
            }
            Expr::If(branch) if !matches!(&*branch.cond, Expr::Let(_)) => {
                self.reject(branch.if_token.span, "only if let is allowed in adapters")
            }
            Expr::Binary(binary)
                if matches!(
                    binary.op,
                    BinOp::Eq(_)
                        | BinOp::Ne(_)
                        | BinOp::Lt(_)
                        | BinOp::Gt(_)
                        | BinOp::Le(_)
                        | BinOp::Ge(_)
                ) =>
            {
                self.reject(binary.op.span(), "comparison in adapter")
            }
            _ => {}
        }
        visit::visit_expr(self, expr);
    }

    fn visit_attribute(&mut self, attr: &'ast syn::Attribute) {
        if self.root
            && attr.path().segments.last().is_some_and(|s| {
                matches!(
                    s.ident.to_string().as_str(),
                    "pyfunction" | "pyclass" | "pymethods"
                )
            })
        {
            self.reject(attr.span(), "move Python exports to a component module");
        }
        if attr.path().is_ident("path") {
            self.reject(attr.span(), "module path overrides are not allowed");
        }
        visit::visit_attribute(self, attr);
    }

    fn visit_item_mod(&mut self, module: &'ast syn::ItemMod) {
        if !self.root
            || module.content.is_some()
            || !MODULES[1..].contains(&module.ident.to_string().as_str())
        {
            self.reject(
                module.ident.span(),
                "expected a flat component declaration in lib.rs",
            );
        }
        visit::visit_item_mod(self, module);
    }

    fn visit_item_fn(&mut self, func: &'ast syn::ItemFn) {
        self.length(&func.sig, &func.block);
        visit::visit_item_fn(self, func);
    }

    fn visit_impl_item_fn(&mut self, method: &'ast syn::ImplItemFn) {
        self.length(&method.sig, &method.block);
        visit::visit_impl_item_fn(self, method);
    }

    fn visit_trait_item_fn(&mut self, method: &'ast syn::TraitItemFn) {
        if let Some(body) = &method.default {
            self.length(&method.sig, body);
        }
        visit::visit_trait_item_fn(self, method);
    }
}

fn inspect(path: &Path, src: &Path) -> io::Result<usize> {
    let mut policy = Policy {
        file: path,
        root: path == src.join("lib.rs"),
        violations: 0,
    };
    if path.parent() != Some(src)
        || !MODULES
            .iter()
            .any(|name| path == src.join(format!("{name}.rs")))
    {
        policy.reject(Span::call_site(), "unexpected adapter source");
    }
    let input = fs::read_to_string(path)?;
    if input.lines().count() > MAX_MODULE_LINES {
        policy.reject(
            Span::call_site(),
            &format!("module exceeds {MAX_MODULE_LINES} lines"),
        );
    }
    match syn::parse_file(&input) {
        Ok(ast) => policy.visit_file(&ast),
        Err(err) => policy.reject(err.span(), &err.to_string()),
    }
    Ok(policy.violations)
}

fn metadata(manifest: &Path) -> io::Result<serde_json::Value> {
    let output = Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .args([
            "metadata",
            "--no-deps",
            "--format-version=1",
            "--manifest-path",
        ])
        .arg(manifest)
        .output()?;
    if !output.status.success() {
        return Err(io::Error::other(String::from_utf8_lossy(&output.stderr)));
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn dependencies(manifest: &Path) -> io::Result<usize> {
    let graph = metadata(manifest)?;
    let packages = graph["packages"]
        .as_array()
        .ok_or_else(|| io::Error::other("invalid metadata"))?;
    let owner = packages
        .iter()
        .find(|p| p["name"] == "mica-py")
        .ok_or_else(|| io::Error::other("mica-py is absent from the workspace"))?;
    let deps = owner["dependencies"]
        .as_array()
        .ok_or_else(|| io::Error::other("missing dependencies"))?;
    let mut count = 0;
    for dep in deps.iter().filter(|d| d["kind"].is_null()) {
        let name = dep["name"]
            .as_str()
            .ok_or_else(|| io::Error::other("unnamed dependency"))?;
        if matches!(name, "serde_json" | "serde" | "pyo3") {
            continue;
        }
        if name.starts_with("mica-")
            && packages.iter().any(|pkg| {
                pkg["name"] == name
                    && dep["path"].as_str().is_some_and(|p| {
                        Path::new(p).join("Cargo.toml")
                            == Path::new(pkg["manifest_path"].as_str().unwrap_or(""))
                    })
            })
        {
            continue;
        }
        eprintln!(
            "{}: unexpected normal dependency {name}",
            manifest.display()
        );
        count += 1;
    }
    Ok(count)
}

fn run(manifest: &Path) -> io::Result<usize> {
    let src = manifest.with_file_name("src");
    if !src.join("lib.rs").is_file() {
        return Err(io::Error::other(format!(
            "missing {}/lib.rs",
            src.display()
        )));
    }
    let mut failures = dependencies(manifest)?;
    let mut dirs = vec![src.clone()];
    let mut sources = Vec::new();
    while let Some(dir) = dirs.pop() {
        for item in fs::read_dir(dir)? {
            let item = item?;
            let path = item.path();
            if item.file_type()?.is_symlink() {
                return Err(io::Error::other(format!(
                    "symlink in adapter: {}",
                    path.display()
                )));
            }
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                sources.push(path);
            }
        }
    }
    sources.sort();
    for path in sources {
        failures += inspect(&path, &src)?;
    }
    Ok(failures)
}

fn main() -> ExitCode {
    let manifest = env::args_os().nth(1).map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../crates/mica-py/Cargo.toml")
    });
    match run(&manifest) {
        Ok(0) => {
            println!("mica-py source policy passed");
            ExitCode::SUCCESS
        }
        Ok(_) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("cannot check mica-py: {err}");
            ExitCode::from(2)
        }
    }
}
