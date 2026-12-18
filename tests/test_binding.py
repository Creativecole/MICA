"""Exercise the binding policy on isolated, non-compiling Rust fixtures."""

from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def checker():
    import json

    build = subprocess.run(
        ["cargo", "build", "--locked", "-p", "mica-binding-check", "--message-format=json"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return next(
        msg["executable"] for line in build.stdout.splitlines()
        if (msg := json.loads(line)).get("executable")
        and msg["target"]["name"] == "mica-binding-check"
    )


@pytest.fixture
def check(tmp_path, checker):
    src = tmp_path / "src"
    src.mkdir()
    (src / "lib.rs").touch()

    def invoke(source, file="isa.rs", deps=""):
        manifest = tmp_path / "Cargo.toml"
        manifest.write_text('[package]\nname="mica-py"\nversion="0.0.0"\nedition="2021"\n' + deps)
        path = src / file
        path.parent.mkdir(exist_ok=True)
        path.write_text(source)
        return subprocess.run([checker, manifest], text=True, capture_output=True)

    return invoke


@pytest.mark.parametrize("body", [
    "for item in xs {}", "while cond {}", "loop {}", "if flag {}",
    "let _ = a == b;", "let _ = a<b;", "let _ = a>=b;",
    "let _ = a!=b;", "let _ = a>b;", "let _ = a<=b;",
    "let _ = || { if flag {} };",
    "assert!(a == b);", "consume!(loop {});",
])
def test_control_flow(check, body):
    result = check("fn f() {\n" + body + "\n}")
    assert result.returncode == 1
    assert "isa.rs:2" in result.stderr


@pytest.mark.parametrize("source", [
    'fn f(){ if let Some(v) = x { consume(v) } }',
    'fn f(){ match x { None => (), Some(_) => () } }',
    'fn f(){ /* if x == 1 { loop {} } */ }',
    'fn f(){ let _ = r#"say "if" while loop for"#; }',
    'impl Display for Thing { fn fmt() {} }',
    'fn f<T: for<\'a> Fn(&\'a str)>() {}',
    'fn f(){ let _ = "if x < y"; } // while',
    'fn f(){ let _ = format!("{} == {}", x, y); }',
])
def test_conversion_and_non_code(check, source):
    result = check(source)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("name", "source"), [
    ("lib.rs", "#[pyfunction] fn f() {}"),
    ("lib.rs", "#[pyo3::pyclass] struct Example;"),
    ("lib.rs", "#[pymethods] impl Example {}"),
    ("lib.rs", "mod nested { fn f() {} }"),
    ("extra.rs", "fn f() {}"),
    ("isa/more.rs", "fn f() {}"),
    ("isa.rs", "fn broken( {"),
    ("isa.rs", "include!(\"other.rs\");"),
    ("isa.rs", "impl S { fn f() {\n" + "\n" * 39 + "} }"),
    ("isa.rs", "#[path = \"side.rs\"] mod hidden;"),
    ("isa.rs", "// line\n" * 401),
    ("isa.rs", "async fn f() {\n" + "\n" * 39 + "}"),
    ("isa.rs", "fn f() {\n" + "\n" * 39 + "}"),
])
def test_layout_and_syntax(check, name, source):
    result = check(source, name)
    assert result.returncode == 1
    assert Path(name).name in result.stderr


def test_inclusive_limits(check):
    result = check("fn f() {\n" + "\n" * 38 + "}\n" + "//\n" * 360)
    assert result.returncode == 0, result.stderr


def test_unapproved_renamed_dependency(check):
    result = check("", deps='[dependencies]\nserde = { package = "regex", version = "1" }')
    assert result.returncode == 1
    assert "regex" in result.stderr


def test_mica_prefix_does_not_exempt_registry_dependency(check):
    result = check("", deps='[dependencies]\nmica-external = "1"')
    assert result.returncode == 1
    assert "mica-external" in result.stderr


def test_unreadable_metadata_fails_closed(check):
    result = check("", deps="[dependencies")
    assert result.returncode == 2
