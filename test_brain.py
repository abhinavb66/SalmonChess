#The project memory in brain/: its index, its links, and the hook that rebuilds the index.
import json
import os
import re
import shutil
import subprocess
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
HOOK = os.path.join(HERE, ".claude", "hooks", "index-brain.sh")
NO_BASH = os.name == "nt" or not shutil.which("bash")

def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()

#The notes in root/brain, named as links name them
def _notes(root):
    brain = os.path.join(root, "brain")
    found = [os.path.relpath(os.path.join(d, f), brain).replace(os.sep, "/")[:-3]
             for d, _, files in os.walk(brain) for f in files if f.endswith(".md")]
    return sorted(n for n in found if n != "index")

def _links(path):
    return re.findall(r"\[\[([^\]#]+)", _read(path))

def _index(root):
    return os.path.join(root, "brain", "index.md")

#Runs the hook as Claude Code does after a tool call on `path`
def _run_hook(root, path):
    call = json.dumps({"tool_name": "Write", "tool_input": {"file_path": path}})
    r = subprocess.run(["bash", HOOK], input=call, capture_output=True, text=True, timeout=60,
                       env=dict(os.environ, CLAUDE_PROJECT_DIR=root))
    assert r.returncode == 0, r.stderr

def test_index_lists_every_note_once():
    assert _links(_index(HERE)) == _notes(HERE), "brain/index.md is out of date: run " \
        "echo brain | CLAUDE_PROJECT_DIR=. bash .claude/hooks/index-brain.sh"

def test_links_lead_to_notes():
    notes = _notes(HERE)
    for n in notes:
        for link in _links(os.path.join(HERE, "brain", n + ".md")):
            assert link in notes, f"brain/{n}.md links to [[{link}]], which doesn't exist"

def test_hook_rebuilds_the_index():
    if NO_BASH:
        return
    with tempfile.TemporaryDirectory(prefix="with space ") as d:
        shutil.copytree(os.path.join(HERE, "brain"), os.path.join(d, "brain"))
        before = _read(_index(d))
        note = os.path.join(d, "brain", "codebase", "a-new-note.md")
        with open(note, "w") as f:
            f.write("# A new note\n")

        _run_hook(d, os.path.join(d, "eval.py"))
        assert _read(_index(d)) == before, "ran for a call that didn't touch the brain"
        _run_hook(d, note)
        assert "codebase/a-new-note" in _links(_index(d))
        assert _links(_index(d)) == _notes(d)

        os.utime(_index(d), (1, 1))
        _run_hook(d, note)
        assert os.path.getmtime(_index(d)) == 1, "rewrote an index that was up to date"

        os.remove(note)
        _run_hook(d, note)
        assert _read(_index(d)) == before

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    if NO_BASH:
        print("skipped the hook: needs bash")
