"""Nextflow process scripts are Python, but nothing imports them.

Each process body is a Python heredoc embedded in a Groovy string. Nothing type
checks it, no linter reads it, and pytest never imports it -- so a renamed helper
or a dropped keyword argument is found only when the task runs. For the
longitudinal family that is the worst case in the pipeline: the base and its
timepoints are gathered behind every cross-sectional reconstruction, so a typo
there surfaces after hours of compute, and the processes carry
`errorStrategy 'ignore'`, which turns it into a subject that silently produced
nothing.

These tests compile each body and resolve the names it calls. Scoped to the
processes this branch added, matching how test_process_resources.py scopes its
own guard; widen deliberately.
"""

import ast
import importlib
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
MODULES = REPO / "modules" / "anatomical.nf"
NF_FILES = sorted((REPO / "workflows").glob("*.nf")) + sorted(
    (REPO / "modules").glob("*.nf")
)

LONGITUDINAL_PROCESSES = [
    "ANAT_SURFACE_RECONSTRUCTION",
    "ANAT_SURFACE_BASE_TEMPLATE",
    "ANAT_SURFACE_BASE_ATLAS",
    "ANAT_SURFACE_BASE_RECON",
    "ANAT_SURFACE_RECONSTRUCTION_LONG",
    "ANAT_SURFACE_LONG_CHANGE_STATS",
]

# Groovy interpolates ${...} into the heredoc before the shell sees it. Every
# occurrence sits where a Python string literal or expression goes, so a bare
# placeholder keeps the body parseable without pretending to know the value.
_INTERPOLATION = re.compile(r"(?<!\\)\$\{[^{}]*\}")


def _process_bodies():
    text = MODULES.read_text()
    bodies = {}
    for name in LONGITUDINAL_PROCESSES:
        start = text.index(f"process {name} {{")
        # The next `process ` at column 0, or end of file.
        nxt = text.find("\nprocess ", start + 1)
        block = text[start : nxt if nxt != -1 else len(text)]
        match = re.search(r"<<EOF\n(.*?)\nEOF", block, re.S)
        assert match, f"no python heredoc found in {name}"
        bodies[name] = _INTERPOLATION.sub("PLACEHOLDER", match.group(1))
    return bodies


BODIES = _process_bodies()


def test_every_process_body_was_found():
    """Guard against the extraction regex silently matching nothing."""
    assert set(BODIES) == set(LONGITUDINAL_PROCESSES)


@pytest.mark.parametrize("name", LONGITUDINAL_PROCESSES)
def test_body_is_valid_python(name):
    ast.parse(BODIES[name], filename=f"{name} script body")


@pytest.mark.parametrize("name", LONGITUDINAL_PROCESSES)
def test_every_import_resolves(name):
    """A renamed helper must fail here, not inside a task hours later."""
    tree = ast.parse(BODIES[name])
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.module is None:
            continue
        if not node.module.startswith(("nhp_mri_prep", "fastsurfer")):
            continue
        module = importlib.import_module(node.module)
        for alias in node.names:
            assert hasattr(module, alias.name), (
                f"{name} imports {alias.name} from {node.module}, which does not "
                f"define it"
            )


@pytest.mark.parametrize("name", LONGITUDINAL_PROCESSES)
def test_keyword_arguments_match_the_functions_they_call(name):
    """The failure mode this file exists for: a kwarg the step no longer takes."""
    import inspect

    tree = ast.parse(BODIES[name])
    imported = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith(("nhp_mri_prep", "fastsurfer"))
        ):
            module = importlib.import_module(node.module)
            for alias in node.names:
                obj = getattr(module, alias.name, None)
                if inspect.isfunction(obj):
                    imported[alias.asname or alias.name] = obj

    checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        func = imported.get(node.func.id)
        if func is None:
            continue
        params = inspect.signature(func).parameters
        accepts_kwargs = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        for kw in node.keywords:
            if kw.arg is None or accepts_kwargs:
                continue
            assert kw.arg in params, (
                f"{name} calls {node.func.id}({kw.arg}=...), but "
                f"{func.__module__}.{func.__qualname__} has no such parameter"
            )
            checked += 1

    if imported:
        assert checked, f"{name}: no keyword arguments checked -- parser broken?"


# -------------------------------------------------------------------------------------------------
# Groovy footguns in the workflow files
# -------------------------------------------------------------------------------------------------

# `(0..<n)` is an IntRange -- an immutable AbstractList. Groovy's sort(Closure)
# mutates in place, so sorting one throws UnsupportedOperationException and takes
# the whole run down with it. `.toList().sort {}` (or `.sort(false) {}`) is the fix.
#
# This shipped in the longitudinal gather closures, where it fires only once
# groupTuple emits -- after every cross-sectional reconstruction has finished. So
# it cost hours per discovery and no test could see it, which is exactly the kind
# of thing a cheap static check should own.
_RANGE_LITERAL = re.compile(r"^\s*\d+\s*\.\.")


def _sorts_a_range_in_place(line):
    """True when `line` sorts a numeric range literal in place.

    A regex cannot do this: `(0..<xs.size()).sort {` and
    `(0..<xs.size()).toList().sort {` differ only in which `(` the `)` before
    `.sort` belongs to, which needs paren matching. So find each `.sort`, walk
    back over the balanced parens immediately preceding it, and ask whether what
    they enclose is a range literal.
    """
    for match in re.finditer(r"\.sort\s*[({]", line):
        head = line[: match.start()].rstrip()
        if not head.endswith(")"):
            continue
        depth, opener = 0, None
        for i in range(len(head) - 1, -1, -1):
            if head[i] == ")":
                depth += 1
            elif head[i] == "(":
                depth -= 1
                if depth == 0:
                    opener = i
                    break
        if opener is not None and _RANGE_LITERAL.match(head[opener + 1 : -1]):
            return True
    return False


@pytest.mark.parametrize("path", NF_FILES, ids=lambda p: p.name)
def test_no_in_place_sort_on_a_range(path):
    offenders = [
        f"{path.name}:{i}: {line.strip()}"
        for i, line in enumerate(path.read_text().splitlines(), 1)
        if _sorts_a_range_in_place(line)
    ]
    assert not offenders, (
        "Sorting a Groovy range in place throws UnsupportedOperationException at "
        "runtime, aborting the pipeline. Use `.toList().sort { ... }`:\n  "
        + "\n  ".join(offenders)
    )


def test_the_range_sort_pattern_actually_matches():
    """Guard against the regex silently matching nothing forever."""
    assert _sorts_a_range_in_place(
        "def order = (0..<ses_list.size()).sort { a, b -> 0 }"
    )
    assert _sorts_a_range_in_place("(0..n).sort {")
    assert _sorts_a_range_in_place("x = (0 ..< n).sort(c)")
    # The fix must not read as the bug -- this is the pair a regex confuses.
    assert not _sorts_a_range_in_place(
        "def order = (0..<ses_list.size()).toList().sort { a, b -> 0 }"
    )
    assert not _sorts_a_range_in_place("things.sort { it }")
    assert not _sorts_a_range_in_place("(names).sort { it }")


# -------------------------------------------------------------------------------------------------
# An output name is derived from the naming template, not from a staged product
# -------------------------------------------------------------------------------------------------

# This is the rule the func2target QC figure broke. It named itself from the
# staged registered BOLD -- which already carried desc-preproc -- and spliced its
# own desc in before the suffix, giving nine published figures with two desc-
# tokens. parse_bids_entities keeps only the last, so the first was lost with no
# error anywhere: QC figures all land in one flat sub-<id>/figures, every QC
# process runs errorStrategy 'ignore', and publishDir defaults to overwrite:false.
#
# Two shapes are checked. Both have no offenders today; each is how the bug got in.

# 1. Splicing a desc into a stem by string replacement. The API cannot see a desc
#    that is already there when it arrives this way.
_SPLICED_DESC = re.compile(r"""\.replace\(\s*['"][^'"]*['"]\s*,\s*f?['"][^'"]*_desc-""")

# 2. Taking a stem from something that is not the run's naming template. The
#    template comes from the raw data and carries no derivative entity; a staged
#    file is a previous step's output and carries them all.
_STEM_CALL = re.compile(r"get_filename_stem\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)")

# The naming templates, and the names this pipeline builds from them.
_NAMING_TEMPLATES = {"bids_name", "bids_naming_template", "bids_output_filename"}

# Arguments whose stem is deliberately not an output name. Each is here with the
# reason it cannot reintroduce the bug:
#   transform_path -- parsed for a to-<label> token to recover a space name; the
#                     stem never becomes a filename.
#   mask_file      -- fed to replace_bids_space, which strips every existing
#                     space entity before inserting, and adds no desc.
_NOT_A_NAME = {"transform_path", "mask_file"}


def _is_comment(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("#") or stripped.startswith("//")


@pytest.mark.parametrize("path", NF_FILES, ids=lambda p: p.name)
def test_no_output_name_splices_a_desc_by_string_replacement(path):
    offenders = [
        f"{path.name}:{i}: {line.strip()}"
        for i, line in enumerate(path.read_text().splitlines(), 1)
        if not _is_comment(line) and _SPLICED_DESC.search(line)
    ]
    assert not offenders, (
        "Set desc through the naming API -- derive_output_name(..., "
        "set_entities={'desc': ...}) or create_bids_output_filename(..., "
        "suffix='desc-...') -- both of which remove whatever the new entity "
        "replaces. A replace cannot see a desc that is already in the stem:\n  "
        + "\n  ".join(offenders)
    )


@pytest.mark.parametrize("path", NF_FILES, ids=lambda p: p.name)
def test_an_output_stem_comes_from_the_naming_template(path):
    offenders = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        if _is_comment(line):
            continue
        for argument in _STEM_CALL.findall(line):
            if argument in _NAMING_TEMPLATES or argument in _NOT_A_NAME:
                continue
            offenders.append(f"{path.name}:{i}: {line.strip()}")
    assert not offenders, (
        "Derive output names from the run's naming template (bids_name), not from "
        "a staged file. A staged file is a previous step's output, so it already "
        "carries space- and desc- entities, and building on it stacks a second "
        "one. If the stem genuinely is not becoming a filename, add the argument "
        "to _NOT_A_NAME with the reason:\n  " + "\n  ".join(offenders)
    )


def test_the_naming_patterns_actually_match():
    """Guard against either regex silently matching nothing forever."""
    # The bug, as it was written.
    assert _SPLICED_DESC.search(
        "stem_with_desc = stem.replace('_bold', f'_desc-{desc_value}_bold', 1)"
    )
    assert _STEM_CALL.findall("stem = get_filename_stem(registered_file)") == [
        "registered_file"
    ]
    # The fixes must not read as the bug -- these are the pairs a regex confuses.
    assert not _SPLICED_DESC.search(
        "qc_output_filename = derive_output_name(bids_name, suffix='bold', "
        "set_entities=qc_entities)"
    )
    assert not _SPLICED_DESC.search("bids_prefix = original_stem.replace('_bold', '')")
    assert _STEM_CALL.findall("original_stem = get_filename_stem(bids_name)") == [
        "bids_name"
    ]


# -------------------------------------------------------------------------------------------------
# Every process must declare a publishDir path
# -------------------------------------------------------------------------------------------------


def _processes_without_publish_dir(path):
    """Process names in `path` whose directive block declares no publishDir."""
    text = path.read_text()
    missing = []
    for match in re.finditer(r"^process\s+(\w+)\s*\{", text, re.M):
        nxt = text.find("\nprocess ", match.start() + 1)
        block = text[match.start() : nxt if nxt != -1 else len(text)]
        # Directives only -- everything before the script body.
        head = re.split(
            r"^\s*(?:script|shell|exec)\s*:", block, maxsplit=1, flags=re.M
        )[0]
        if "publishDir" not in head:
            missing.append(match.group(1))
    return missing


@pytest.mark.parametrize(
    "path", sorted((REPO / "modules").glob("*.nf")), ids=lambda p: p.name
)
def test_every_process_declares_a_publish_dir(path):
    """A process with no publishDir inherits a pathless default and dies.

    nextflow.config sets `publishDir = [mode: 'copy', overwrite: false]` for every
    process -- with no `path`. A process that declares its own supplies the path
    and is fine; one that declares none inherits that dict verbatim and is killed
    while being finalized, with "Target path for directive publishDir cannot be
    null" -- after its work is done, which for the base template is a multi-hour
    robust average.

    A process that should not publish still needs a path: give it one and add
    `enabled: false`, as ANAT_BIAS_CORRECTION and ANAT_SURFACE_BASE_TEMPLATE do.
    """
    missing = _processes_without_publish_dir(path)
    assert not missing, (
        f"{path.name}: {', '.join(missing)} declare no publishDir, so they "
        f"inherit the pathless default from nextflow.config and will fail at task "
        f"finalization. Add a publishDir with a real path (plus `enabled: false` "
        f"if it should not actually publish)."
    )


def test_the_config_default_publish_dir_still_has_no_path():
    """Pin the assumption the test above rests on.

    If nextflow.config ever gains a default `path`, that test is checking nothing
    and should be reconsidered rather than left as decoration.
    """
    config = (REPO / "nextflow.config").read_text()
    block = re.search(r"publishDir\s*=\s*\[(.*?)\]", config, re.S)
    assert block, "no default publishDir found in nextflow.config"
    assert "path" not in block.group(1), (
        "nextflow.config's default publishDir now sets a path; "
        "test_every_process_declares_a_publish_dir may no longer be needed"
    )


# Nextflow keeps each workflow body's source as one Java string constant, which the
# class file caps at 65535 UTF-16 units; a longer body fails with "Module compilation
# error ... String too long" before the run starts. ANAT_WF sits close to it.
_WORKFLOW_BODY_LIMIT = 65535


@pytest.mark.parametrize(
    "path", sorted((REPO / "workflows").glob("*.nf")) + [REPO / "main.nf"], ids=lambda p: p.name
)
def test_workflow_bodies_fit_in_a_java_string_constant(path):
    text = path.read_text()
    for match in re.finditer(r"^workflow\b[^\n{]*\{", text, re.M):
        end = text.find("\n}\n", match.start())
        body = text[match.start() : end if end != -1 else len(text)]
        units = len(body.encode("utf-16-le")) // 2
        assert units < _WORKFLOW_BODY_LIMIT, (
            f"{path.name}: `{match.group(0)}` body is {units} chars; Nextflow refuses "
            f"over {_WORKFLOW_BODY_LIMIT}. Move logic into a sub-workflow or helper."
        )


# -------------------------------------------------------------------------------------------------
# ANAT_PUBLISH_PHASE1: the native space follows the anatomical's role
# -------------------------------------------------------------------------------------------------


def _publish_phase1_namer(native_space):
    text = MODULES.read_text()
    start = text.index("process ANAT_PUBLISH_PHASE1 {")
    block = text[start : text.find("\nprocess ", start + 1)]
    body = _INTERPOLATION.sub("PLACEHOLDER", re.search(r"<<EOF\n(.*?)\nEOF", block, re.S).group(1))
    tree = ast.parse(body)
    keep = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("replace_desc_with_preproc", "validate_preproc_modality")
        or isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "_VALID_PREPROC_SUFFIXES" for t in n.targets)
    ]
    ns = {"re": re, "Path": Path, "native_space": native_space}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "ANAT_PUBLISH_PHASE1", "exec"), ns)
    return ns


@pytest.mark.parametrize(
    "native_space,src,expected",
    [
        ("T1w", "sub-01_ses-a_desc-biascorrect_T1w.nii.gz", "sub-01_ses-a_space-T1w_desc-preproc_T1w.nii.gz"),
        # a secondary T2w is published on the T1w grid
        ("T1w", "sub-01_ses-a_desc-biascorrect_T2w_brain.nii.gz", "sub-01_ses-a_space-T1w_desc-preproc_T2w_brain.nii.gz"),
        # a T2w-only subject's T2w is published in its own space
        ("T2w", "sub-01_ses-a_space-scanner_desc-biascorrect_T2w.nii.gz", "sub-01_ses-a_space-T2w_desc-preproc_T2w.nii.gz"),
        ("T2w", "sub-01_ses-a_desc-biascorrect_T2w_brain.nii.gz", "sub-01_ses-a_space-T2w_desc-preproc_T2w_brain.nii.gz"),
    ],
)
def test_publish_phase1_names_the_native_space(native_space, src, expected):
    ns = _publish_phase1_namer(native_space)
    name = ns["replace_desc_with_preproc"](src)
    assert str(name) == expected
    ns["validate_preproc_modality"](name, src)


def test_publish_phase1_callers_pass_a_role():
    wf = (REPO / "workflows" / "anatomical_workflow.nf").read_text()
    assert "ANAT_PUBLISH_PHASE1(phase1_publish_input, config_file, 'primary')" in wf
    assert "ANAT_PUBLISH_T2W(t2w_publish_input, config_file, 'secondary')" in wf
