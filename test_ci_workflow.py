#Runs the shell of engine-ci.yml steps, as written there, against stub tools.
#Needs bash and jq (both on the CI runners); skips where they're missing.
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap

from ci import report

HERE = os.path.dirname(os.path.abspath(__file__))
WORKFLOW = os.path.join(HERE, ".github", "workflows", "engine-ci.yml")
SKIP = os.name == "nt" or not (shutil.which("bash") and shutil.which("jq"))

#The `run: |` block of the named step (no yaml parser among the dependencies)
def step_script(name):
    with open(WORKFLOW, encoding="utf-8") as f:
        lines = f.read().split("\n")
    i = next(i for i, l in enumerate(lines) if l.strip() == "- name: " + name)
    i = next(j for j in range(i, len(lines)) if lines[j].strip() == "run: |")
    indent = len(lines[i]) - len(lines[i].lstrip())
    body = []
    for l in lines[i + 1:]:
        if l.strip() and len(l) - len(l.lstrip()) <= indent:
            break
        body.append(l)
    return textwrap.dedent("\n".join(body))

def _stub(path, source):
    with open(path, "w") as f:
        f.write("#!%s\n%s" % (sys.executable, textwrap.dedent(source)))
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)

#`bin/` in d is first on PATH; flags match the workflow's `shell: bash`
def _run_step(name, d, env):
    env = dict(os.environ, PATH=os.path.join(d, "bin") + os.pathsep + os.environ["PATH"], **env)
    return subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step_script(name)],
                          cwd=d, env=env, capture_output=True, text=True, timeout=60)

#Stands in for `python` and both venvs' pythons. bench.py runs fail when the
#tree (--root) has an engine listed in $BROKEN_PR / $BROKEN_BASE.
_FAKE_PYTHON = """
    import json, os, shutil, sys
    a = sys.argv[1:]
    if a[:3] == ["-m", "maturin", "build"]:
        with open(os.path.join(os.environ["GITHUB_WORKSPACE"], "builds.log"), "a") as f:
            f.write(os.path.relpath(os.getcwd(), os.environ["GITHUB_WORKSPACE"]) + "\\n")
    elif a[:2] == ["-m", "venv"]:
        os.makedirs(a[2] + "/bin")
        shutil.copy(__file__, a[2] + "/bin/python")
    elif a[:1] == ["ci/bench.py"]:
        opt = dict(zip(a[1::2], a[2::2]))
        engines = opt["--engines"].split(",")
        broken = os.environ.get("BROKEN_BASE" if opt["--root"] == "base" else "BROKEN_PR", "")
        if set(engines) & set(broken.split(",")):
            sys.exit(1)
        with open(opt["--out"], "w") as f:
            json.dump({e: {"nps": 1000.0, "nodes": 1} for e in engines}, f)
"""

def _bench(**env):
    with tempfile.TemporaryDirectory() as d:
        for sub in ("bin", "rust", "base/rust"):
            os.makedirs(os.path.join(d, sub))
        _stub(os.path.join(d, "bin", "python"), _FAKE_PYTHON)
        r = _run_step("Benchmark PR and main", d,
                      dict(env, ENGINES='["salmon","pure"]', GITHUB_WORKSPACE=d))
        return r, report.load_bench(d)

def _render(bench):
    g = {(e, ref): {a: [1.0, 0.0] for a in report.matrix.ENGINES[e]["anchors"]}
         for e in ("salmon", "pure") for ref in ("pr", "base")}
    return report.render(["salmon", "pure"], g, bench, 2, "abc1234")

def test_base_bench_failure_stays_with_its_engine():
    if SKIP:
        return
    r, bench = _bench(BROKEN_BASE="pure")
    assert r.returncode == 0, r.stderr
    assert "::warning::" in r.stdout
    md, ok = _render(bench)
    salmon, pure = md.split("### SalmonNNUEPure")
    assert ok
    assert "bench incompatible" in pure and "bench incompatible" not in salmon
    assert "1.0k (1.0–1.0k) | 1.0k (1.0–1.0k)" in salmon
    assert [sum(e in rep for rep in bench["base"]) for e in ("salmon", "pure")] == [3, 0]

#Deliberate: only main may be unbenchable. A PR that breaks its bench fails.
def test_pr_bench_failure_fails_step_and_report():
    if SKIP:
        return
    for broken in ("salmon", "pure"):
        r, bench = _bench(BROKEN_PR=broken)
        assert r.returncode != 0, broken
        md, ok = _render(bench)
        assert not ok and "Failed" in md, broken

#Comments come in pages of one, to cover --paginate; --jq is run by the real jq
_FAKE_GH = """
    import json, os, subprocess, sys
    a = sys.argv[1:]
    with open("gh.log", "a") as f:
        f.write(json.dumps(a) + "\\n")
    if "--jq" in a:
        with open("comments.json") as f:
            for c in json.load(f):
                subprocess.run(["jq", "-r", a[a.index("--jq") + 1]], input=json.dumps([c]),
                               text=True, check=True)
"""

_FAKE_REPORT = """
    import os, sys
    with open(sys.argv[sys.argv.index("--out") + 1], "w") as f:
        f.write("<!-- engine-ci-report -->\\nbody\\n")
    sys.exit(int(os.environ["REPORT_STATUS"]))
"""

def _comment(i, login, body):
    return {"id": i, "user": {"login": login}, "body": body}

#Returns (exit code, gh calls) of the report job's render-and-post step
def _post(comments, same_repo="true", report_status="0"):
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "bin"))
        _stub(os.path.join(d, "bin", "python"), _FAKE_REPORT)
        _stub(os.path.join(d, "bin", "gh"), _FAKE_GH)
        with open(os.path.join(d, "comments.json"), "w") as f:
            json.dump(comments, f)
        r = _run_step("Render and post report", d, {
            "ENGINES": "[]", "SHA": "abc1234", "SAME_REPO": same_repo, "PR": "7",
            "GAUNTLET": "skipped", "BENCH": "skipped", "REPORT_STATUS": report_status,
            "GITHUB_REPOSITORY": "o/r", "GITHUB_STEP_SUMMARY": os.path.join(d, "summary.md")})
        log = os.path.join(d, "gh.log")
        calls = []
        if os.path.exists(log):
            with open(log) as f:
                calls = [json.loads(l) for l in f]
        return r.returncode, calls

_BOT = "github-actions[bot]"
_OTHERS = [_comment(2, "someone", "<!-- engine-ci-report -->\nquoted by a person"),
           _comment(3, _BOT, "coverage, mentions <!-- engine-ci-report --> midway")]
_CREATE = ["pr", "comment", "7", "--body-file", "report.md"]

def test_report_edits_the_marked_bot_comment():
    if SKIP:
        return
    ours = _comment(1, _BOT, "<!-- engine-ci-report -->\nold")
    status, calls = _post([ours] + _OTHERS)
    assert status == 0
    assert calls[0][:3] == ["api", "--paginate", "repos/o/r/issues/7/comments"]
    assert calls[1:] == [["api", "--method", "PATCH", "repos/o/r/issues/comments/1",
                          "-F", "body=@report.md"]]

def test_report_creates_a_comment_when_none_is_marked():
    if SKIP:
        return
    status, calls = _post(_OTHERS)
    assert status == 0 and calls[1:] == [_CREATE]

def test_failed_report_still_posts():
    if SKIP:
        return
    status, calls = _post([], report_status="1")
    assert status == 1 and calls[1:] == [_CREATE]

#A fork's token is read-only
def test_fork_pr_posts_nothing():
    if SKIP:
        return
    assert _post([], same_repo="false") == (0, [])

#test_nnue.py's NumPy-vs-torch check skips without torch, so CI must not
def test_torch_step_fails_unless_torch_imports():
    if SKIP:
        return
    for import_status in (0, 1):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "bin"))
            _stub(os.path.join(d, "bin", "pip"), """
                import sys
                with open("pip.log", "w") as f:
                    f.write(" ".join(sys.argv[1:]))
            """)
            _stub(os.path.join(d, "bin", "python"), """
                import sys
                sys.exit(%d if sys.argv[1:] == ["-c", "import torch"] else 2)
            """ % import_status)
            r = _run_step("Install CPU torch", d, {})
            with open(os.path.join(d, "pip.log")) as f:
                assert f.read() == ("install -r requirements-train.txt "
                                    "--index-url https://download.pytorch.org/whl/cpu")
        assert r.returncode == import_status, r.stderr

#Every engine searches in Rust, so no gauntlet or bench job may skip the build
def test_rust_is_built_for_every_engine():
    with open(WORKFLOW, encoding="utf-8") as f:
        lines = [l.strip() for l in f.read().split("\n")]
    conditions = [l for l in lines if l.startswith("if:") and ("matrix.engine" in l or "nnue" in l)]
    assert conditions == []

def test_bench_builds_rust_for_any_engine_alone():
    if SKIP:
        return
    for engine in ("salmon", "nnue", "pure", "deep"):
        with tempfile.TemporaryDirectory() as d:
            for sub in ("bin", "rust", "base/rust"):
                os.makedirs(os.path.join(d, sub))
            _stub(os.path.join(d, "bin", "python"), _FAKE_PYTHON)
            r = _run_step("Benchmark PR and main", d,
                          {"ENGINES": json.dumps([engine]), "GITHUB_WORKSPACE": d})
            assert r.returncode == 0, r.stderr
            with open(os.path.join(d, "builds.log")) as f:
                assert f.read().split() == ["rust", "base/rust"], engine

#A PR's base.sha can be older than the main it is merged with for the run. Then
#main's own newer commits would be measured, and reported, as the PR's.
def test_pr_is_compared_with_the_main_it_is_merged_into():
    if SKIP:
        return
    with tempfile.TemporaryDirectory() as d:
        for sub in ("bin", "repo"):
            os.makedirs(os.path.join(d, sub))
        _stub(os.path.join(d, "bin", "python"), """
            import os, sys
            print('files=' + sys.stdin.read().replace('\\n', ' '))
            print('added=' + os.environ['ADDED'].replace('\\n', ' '))
        """)
        repo = os.path.join(d, "repo")
        def git(*a):
            return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                                  cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
        def commit(name):
            open(os.path.join(repo, name), "w").close()
            git("add", name)
            git("commit", "-m", name)
            return git("rev-parse", "HEAD")
        git("init", "-b", "main")
        commit("start.py")
        git("checkout", "-b", "pr")
        commit("pr.py")
        git("checkout", "main")
        new = commit("other_pr.py")
        git("update-ref", "refs/remotes/origin/main", new)
        out = os.path.join(d, "out")
        #a PR run checks out its merge into main; a dispatch run, the branch itself
        for event, checkout in (("pull_request", ["merge", "--no-ff", "-m", "merge", "pr"]),
                                ("workflow_dispatch", ["checkout", "pr"])):
            git(*checkout)
            open(out, "w").close()
            env = dict(os.environ, PATH=os.path.join(d, "bin") + os.pathsep + os.environ["PATH"],
                       GITHUB_EVENT_NAME=event, GITHUB_OUTPUT=out)
            r = subprocess.run(["bash", "-eo", "pipefail", "-c", step_script("Compare with main")],
                               cwd=repo, env=env, capture_output=True, text=True, timeout=60)
            assert r.returncode == 0, r.stderr
            with open(out) as f:
                assert f.read().split() == ["base=" + new, "files=pr.py", "added=pr.py"], (event, r.stdout)

if __name__ == "__main__":
    if SKIP:
        print("skipped: needs bash and jq")
        sys.exit(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
