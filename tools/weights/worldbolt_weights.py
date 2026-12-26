#!/usr/bin/env python3
# SPDX-License-Identifier: EUPL-1.2
# Author: Ambroise Leclerc
"""Finds, fetches and inspects weights published by others, and keeps a record of where each came from.

    search QUERY          models on the Hugging Face Hub that match
    info REPO             what one repository of the Hub holds: its files, its licence, its revision
    fetch REPO FILE...    downloads files of a repository at a pinned revision, checks them, records them
    catalogue             the weights of the models of the bibliography, and of a few others
    catalogue fetch ID    fetches the files the catalogue lists for one model
    catalogue decisions   what was decided of each model for ultrasound, and why
    inspect FILE          what a safetensors file holds: its tensors, their types, its digest
    list                  what was fetched so far

What is fetched goes under `.cache/weights/`, which Git ignores: weights from elsewhere are never
committed without a record of their licence (ADR-013). Each file gets a `PROVENANCE.json` beside
it: the repository, the revision it was pinned to, its size, its SHA-256 digest, the licence the
repository states, and the day. A file whose digest is not the one its publisher gives is refused.

The licence printed is what the repository says of itself. Reading it, and what it allows, is for
whoever uses the weights: this tool reports, it does not judge.

Nothing here is part of the workshop's executable. It needs Python 3.9 or later and nothing else.
Requests go to huggingface.co with no account. Set HF_TOKEN yourself for a repository that asks
for one; the tool never stores it.
"""

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import struct
import sys
import urllib.error
import urllib.parse
import urllib.request

HUB = "https://huggingface.co"
ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / ".cache" / "weights"
CATALOGUE = pathlib.Path(__file__).resolve().parent / "catalogue.json"
ELEMENT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
                 "U16": 2, "U32": 4, "U64": 8}
#: What the engine of the workshop reads today (src/compute/Safetensors.cppm).
READ_BY_THE_ENGINE = {"F32", "F16", "BF16"}


class Refusal(Exception):
    """Something this tool will not do, with the reason."""


def human(size):
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" or value >= 100 else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def request(url):
    headers = {}
    token = os.environ.get("HF_TOKEN")
    if token and urllib.parse.urlparse(url).netloc == urllib.parse.urlparse(HUB).netloc:
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def get_json(url):
    try:
        with urllib.request.urlopen(request(url), timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code in (401, 403):
            # The Hub answers the same to a visitor for a repository that does not exist.
            raise Refusal(f"{url} does not exist, or asks for an account or an accepted agreement (HTTP {error.code}): "
                          "check the name; if it is gated, accept its terms on the Hub and set HF_TOKEN, if you may") from error
        if error.code == 404:
            raise Refusal(f"{url} does not exist") from error
        raise Refusal(f"{url} answered HTTP {error.code}") from error
    except urllib.error.URLError as error:
        raise Refusal(f"{url} could not be reached: {error.reason}") from error


def licence_of(model):
    """The licence a repository states, from its card or its tags. None when it states none."""
    card = model.get("cardData") or {}
    licence = card.get("license") or card.get("license_name")
    if isinstance(licence, list):
        licence = ", ".join(licence)
    if not licence:
        for tag in model.get("tags") or []:
            if tag.startswith("license:"):
                licence = tag[len("license:"):]
    return licence


def command_search(arguments):
    query = {"search": arguments.query, "limit": str(arguments.limit), "full": "true", "sort": "downloads", "direction": "-1"}
    if arguments.safetensors:
        query["filter"] = "safetensors"
    models = get_json(f"{HUB}/api/models?{urllib.parse.urlencode(query)}")
    if not models:
        print("nothing on the Hub matches")
        return 0
    print(f"{'repository':<52} {'downloads':>10}  {'licence':<22} {'gated':<6} task")
    for model in models:
        print(f"{model['id']:<52} {model.get('downloads', 0):>10}  {(licence_of(model) or 'not stated'):<22} "
              f"{'yes' if model.get('gated') else 'no':<6} {model.get('pipeline_tag') or ''}")
    print("\nThe licence is what each repository says of itself. `info REPO` lists its files.")
    return 0


def repository(repo, revision, kind="model"):
    """What the Hub says of a repository. Some authors publish weights in a repository of the dataset kind."""
    suffix = f"/revision/{urllib.parse.quote(revision, safe='')}" if revision else ""
    return get_json(f"{HUB}/api/{kind}s/{repo}{suffix}?blobs=true")


def command_info(arguments):
    model = repository(arguments.repo, arguments.revision, arguments.type)
    print(f"repository  {model['id']}")
    print(f"revision    {model.get('sha', 'not given')}")
    print(f"licence     {licence_of(model) or 'not stated'}")
    print(f"gated       {'yes: ' + str(model['gated']) if model.get('gated') else 'no'}")
    print(f"modified    {model.get('lastModified', 'not given')}")
    parameters = (model.get("safetensors") or {}).get("parameters") or {}
    if parameters:
        print("parameters  " + ", ".join(f"{count:,} of {kind}" for kind, count in sorted(parameters.items())))
    print("files")
    for sibling in model.get("siblings") or []:
        size = sibling.get("size")
        digest = (sibling.get("lfs") or {}).get("sha256", "")
        print(f"  {human(size) if size is not None else '?':>10}  {sibling['rfilename']}" + (f"  sha256 {digest[:12]}" if digest else ""))
    return 0


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(repo, files, revision, expected=None, kind="model"):
    """Downloads `files` of `repo` at `revision`, pinned to the commit the Hub resolves it to."""
    model = repository(repo, revision, kind)
    commit = model.get("sha")
    if not commit:
        raise Refusal(f"the Hub gives no revision for {repo}: nothing to pin")
    known = {sibling["rfilename"]: sibling for sibling in model.get("siblings") or []}
    folder = CACHE / "huggingface" / repo / commit
    for name in files:
        if name not in known:
            raise Refusal(f"{repo} has no file '{name}' at revision {commit[:12]}: `info {repo}` lists its files")
        published = (known[name].get("lfs") or {}).get("sha256")
        wanted = (expected or {}).get(name) or published
        target = folder / name
        if target.exists():
            have = sha256_of(target)
            if wanted and have != wanted:
                raise Refusal(f"{target} is already there with another digest ({have[:12]}) than expected ({wanted[:12]}): remove it to fetch again")
            print(f"already there  {target.relative_to(ROOT)}  sha256 {have}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        url = f"{HUB}/{'datasets/' if kind == 'dataset' else ''}{repo}/resolve/{commit}/{urllib.parse.quote(name)}"
        digest = hashlib.sha256()
        size = 0
        try:
            with urllib.request.urlopen(request(url), timeout=60) as response, open(partial, "wb") as out:
                for block in iter(lambda: response.read(1 << 20), b""):
                    out.write(block)
                    digest.update(block)
                    size += len(block)
        except urllib.error.HTTPError as error:
            partial.unlink(missing_ok=True)
            raise Refusal(f"{url} answered HTTP {error.code}" +
                          (": the repository asks for an account or an accepted agreement" if error.code in (401, 403) else "")) from error
        except urllib.error.URLError as error:
            partial.unlink(missing_ok=True)
            raise Refusal(f"{url} could not be reached: {error.reason}") from error
        got = digest.hexdigest()
        if wanted and got != wanted:
            partial.unlink()
            raise Refusal(f"{name} arrived with the digest {got}, and {wanted} was expected: it was not kept")
        partial.rename(target)
        record = {
            "source": "huggingface",
            "repository": repo,
            "revision": commit,
            "file": name,
            "url": url,
            "bytes": size,
            "sha256": got,
            "sha256_checked_against": "the digest the Hub gives for the file" if published else
                                      ("the digest of the catalogue" if wanted else "nothing: the Hub gives none for this file"),
            "licence_stated_by_the_repository": licence_of(model),
            "gated": bool(model.get("gated")),
            "fetched_on": datetime.date.today().isoformat(),
        }
        provenance = target.with_name(target.name + ".PROVENANCE.json")
        provenance.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(f"fetched  {target.relative_to(ROOT)}  {human(size)}  sha256 {got}")
        print(f"         licence stated by the repository: {record['licence_stated_by_the_repository'] or 'none'}")
    return 0


def command_fetch(arguments):
    return fetch(arguments.repo, arguments.files, arguments.revision, kind=arguments.type)


def read_catalogue():
    try:
        return json.loads(CATALOGUE.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise Refusal(f"{CATALOGUE} is missing") from error


def command_catalogue(arguments):
    catalogue = read_catalogue()
    entries = catalogue["models"]
    if arguments.action == "list":
        print(f"Checked on {catalogue['checked_on']}. Licences are those each publisher states; read them before use.\n")
        print(f"{'id':<34} {'from':<16} {'licence, as stated':<28} {'gated':<6} {'safetensors':<12} where")
        for entry in entries:
            licence = entry.get("licence") or "not stated"
            licence = licence if len(licence) <= 27 else licence[:24] + "..."
            where = entry.get("repo") or "-"
            print(f"{entry['id']:<34} {(entry.get('bibliography') or '(not in it)'):<16} {licence:<28} "
                  f"{'yes' if entry.get('gated') else 'no':<6} {'yes' if entry.get('safetensors') else 'no':<12} "
                  f"{entry['source']}:{where if len(where) <= 60 else where[:57] + '...'}")
        print("\nNo public weights were found for: " + "; ".join(catalogue.get("no_public_weights_found", [])) + ".")
        print("\nThe engine reads safetensors files only. `catalogue show ID` gives the files, the whole licence statement and the notes;")
        print("`catalogue fetch ID` fetches the safetensors files of an entry that is on the Hugging Face Hub.")
        return 0
    if arguments.action == "decisions":
        decided = [entry for entry in entries if entry.get("subject")]
        undecided = [entry["id"] for entry in decided if not all((entry.get("decision") or {}).get(key) for key in ("taken_on", "what", "why", "would_take"))]
        if undecided:
            raise Refusal("no decision is written for: " + ", ".join(undecided))
        for entry in decided:
            decision = entry["decision"]
            print(f"{entry['id']} ({entry['subject']}): {decision['what']}, {decision['taken_on']}")
            print(f"    licence, as stated: {entry.get('licence') or 'not stated'}")
            print(f"    why: {decision['why']}")
            print(f"    what it would take: {decision['would_take']}")
        print(f"\n{len(decided)} models, each with its decision.")
        return 0
    found = [entry for entry in entries if entry["id"] == arguments.id]
    if not found:
        raise Refusal(f"the catalogue has no '{arguments.id}': `catalogue list` gives the ids")
    entry = found[0]
    if arguments.action == "show":
        print(json.dumps(entry, indent=2))
        return 0
    if entry.get("source") != "huggingface" or not entry.get("repo"):
        raise Refusal(f"'{entry['id']}' is not on the Hugging Face Hub but at {entry.get('repo') or 'no known place'}: "
                      "this tool does not fetch it. `catalogue show` gives its files and its notes")
    if entry.get("gated"):
        print(f"note: {entry['repo']} is gated: its terms must be accepted on the Hub with your account, and HF_TOKEN set")
    files = [file["path"] for file in entry.get("files") or [] if arguments.all or file.get("format") == "safetensors"]
    if not files:
        raise Refusal(f"'{entry['id']}' lists no safetensors file, the only kind the engine reads: "
                      "`catalogue fetch ID --all` fetches what it lists")
    return fetch(entry["repo"], files, entry.get("revision"), kind=entry.get("repo_type") or "model")


def read_header(path):
    """The header of a safetensors file and the size of its data, with the checks the engine makes."""
    size = os.path.getsize(path)
    with open(path, "rb") as file:
        start = file.read(8)
        if len(start) != 8:
            raise Refusal(f"{path} is too short to be a safetensors file")
        (length,) = struct.unpack("<Q", start)
        if length > 100 * 1024 * 1024 or length > size - 8:
            raise Refusal(f"{path} declares a header of {length} bytes")
        try:
            header = json.loads(file.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise Refusal(f"{path} does not hold a safetensors header: {error}") from error
    if not isinstance(header, dict):
        raise Refusal(f"the header of {path} is not an object")
    return header, size - 8 - length


def command_inspect(arguments):
    header, data_bytes = read_header(arguments.file)
    metadata = header.pop("__metadata__", {}) or {}
    by_type = {}
    rows = []
    for name, tensor in header.items():
        dtype = tensor.get("dtype", "?")
        shape = tensor.get("shape", [])
        begin, end = tensor.get("data_offsets", [0, 0])
        count = 1
        for extent in shape:
            count *= extent
        if end > data_bytes or begin > end or count * ELEMENT_BYTES.get(dtype, 0) != end - begin:
            raise Refusal(f"'{name}' declares offsets or a shape that do not fit the file")
        entry = by_type.setdefault(dtype, [0, 0, 0])
        entry[0] += 1
        entry[1] += count
        entry[2] += end - begin
        rows.append((name, dtype, shape, end - begin))
    print(f"file        {arguments.file}")
    print(f"size        {human(os.path.getsize(arguments.file))}")
    print(f"sha256      {sha256_of(arguments.file)}")
    print(f"tensors     {len(rows)}")
    for dtype, (tensors, elements, size) in sorted(by_type.items()):
        note = "read by the engine" if dtype in READ_BY_THE_ENGINE else "not read by the engine"
        print(f"  {dtype:<5} {tensors:>6} tensors  {elements:>14,} elements  {human(size):>10}  {note}")
    if metadata:
        print("metadata")
        for key, value in sorted(metadata.items()):
            text = str(value)
            print(f"  {key}: {text if len(text) <= 100 else text[:97] + '...'}")
    shown = rows if arguments.all else rows[:arguments.limit]
    print("first tensors" if len(shown) < len(rows) else "tensors, by name")
    for name, dtype, shape, size in sorted(shown):
        print(f"  {name:<56} {dtype:<5} {str(shape):<22} {human(size):>10}")
    if len(shown) < len(rows):
        print(f"  ... and {len(rows) - len(shown)} more: --all lists them")
    return 0


def command_list(_arguments):
    records = sorted(CACHE.rglob("*.PROVENANCE.json")) if CACHE.exists() else []
    if not records:
        print(f"nothing was fetched yet under {CACHE.relative_to(ROOT)}")
        return 0
    for path in records:
        record = json.loads(path.read_text(encoding="utf-8"))
        target = path.with_name(path.name[:-len(".PROVENANCE.json")])
        state = "present" if target.exists() else "MISSING"
        print(f"{record['repository']}@{record['revision'][:12]}  {record['file']}  {human(record['bytes'])}  "
              f"sha256 {record['sha256'][:12]}  licence: {record['licence_stated_by_the_repository'] or 'none stated'}  {state}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="models on the Hugging Face Hub that match")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=20)
    search.add_argument("--safetensors", action="store_true", help="only repositories that hold safetensors files")
    search.set_defaults(run=command_search)
    info = commands.add_parser("info", help="what one repository of the Hub holds")
    info.add_argument("repo")
    info.add_argument("--revision")
    info.add_argument("--type", choices=["model", "dataset"], default="model", help="the kind of repository (default: model)")
    info.set_defaults(run=command_info)
    fetching = commands.add_parser("fetch", help="downloads files of a repository at a pinned revision")
    fetching.add_argument("repo")
    fetching.add_argument("files", nargs="+")
    fetching.add_argument("--revision")
    fetching.add_argument("--type", choices=["model", "dataset"], default="model", help="the kind of repository (default: model)")
    fetching.set_defaults(run=command_fetch)
    catalogue = commands.add_parser("catalogue", help="the weights of the models of the bibliography")
    catalogue.add_argument("action", nargs="?", default="list", choices=["list", "show", "fetch", "decisions"])
    catalogue.add_argument("id", nargs="?")
    catalogue.add_argument("--all", action="store_true", help="with fetch: every listed file, not only safetensors")
    catalogue.set_defaults(run=command_catalogue)
    inspect = commands.add_parser("inspect", help="what a safetensors file holds")
    inspect.add_argument("file")
    inspect.add_argument("--limit", type=int, default=24)
    inspect.add_argument("--all", action="store_true")
    inspect.set_defaults(run=command_inspect)
    listing = commands.add_parser("list", help="what was fetched so far")
    listing.set_defaults(run=command_list)
    arguments = parser.parse_args(argv)
    if arguments.command == "catalogue" and arguments.action in ("show", "fetch") and not arguments.id:
        parser.error("catalogue show and catalogue fetch need an id")
    try:
        return arguments.run(arguments)
    except Refusal as refusal:
        print(f"worldbolt_weights: {refusal}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
