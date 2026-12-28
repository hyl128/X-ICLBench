"""Verify the ICL009 reference bundle and prepare a native asset overlay."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import sys
import tarfile


TASK = Path(__file__).resolve().parents[1]
MANIFEST = TASK / "assets" / "repro-manifest.json"
CATEGORIES = ("icl009_camera_visual_v50b", "icl009_camera_00002_colored", "icl009_toy")
RIGID = Path("Object/RoboDojo/Rigid")


def verify(bundle, manifest):
    digest = hashlib.sha256()
    with bundle.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != manifest["bundle_sha256"]:
        raise ValueError("Resource bundle SHA-256 differs from the reference manifest")
    with tarfile.open(bundle, "r:gz") as archive:
        members = archive.getmembers()
        if len(members) != len(manifest["files"]) or set(manifest["files"]) != {m.name for m in members}:
            raise ValueError("Bundle membership differs from the reference manifest")
        for member in members:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or ".." in name.parts or "\\" in member.name:
                raise ValueError(f"Unsupported bundle entry {member.name}")
            if member.size != manifest["files"][member.name]:
                raise ValueError(f"Unexpected size for {member.name}")
        for split, reference in manifest["reference_episodes"].items():
            name = f"layouts/{split}/layout.json"
            data = archive.extractfile(name).read()
            layout = json.loads(data)
            path = TASK / "assets" / "reference_layouts" / split / "layout.json"
            if json.loads(path.read_bytes()) != layout:
                raise ValueError(f"Tracked {split} layout differs from the validated source")
            digest = hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            if digest != reference["layout_sha256"]:
                raise ValueError(f"Validated {split} layout fingerprint does not match")


def prepare(bundle, manifest, output, robodojo, official_assets, clutter):
    sys.path.insert(0, str(TASK.parents[1]))
    from collection_pipeline.asset_overlay import reference_overlay

    for path in (robodojo, official_assets / RIGID, official_assets / "Robots"):
        if not path.is_dir():
            raise ValueError(f"Missing runtime or asset directory: {path}")
    stand = official_assets / "Object/RoboDojo/Geometry/camera_stand/00000/object.usd"
    if not stand.is_file() or not clutter.is_file():
        raise ValueError("Provide the official camera stand and unified Hard clutter catalog")
    output.mkdir(parents=True, exist_ok=False)
    with tarfile.open(bundle, "r:gz") as archive:
        for member in archive:
            item = output / "bundle" / member.name
            item.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, item.open("xb") as target:
                shutil.copyfileobj(source, target)

    overlay = output / "Assets"
    (overlay / RIGID).mkdir(parents=True)
    for category in CATEGORIES:
        (overlay / RIGID / category).symlink_to(output / "bundle/overlay" / RIGID / category,
                                                  target_is_directory=True)
    reference_overlay(official_assets, overlay)
    resources = output / "bundle/resources"
    env = dict(manifest["replay_environment"])
    env.update(ROBODOJO_ROOT=robodojo, ROBODOJO_ASSET_ROOT=overlay, ROBODOJO_CLUTTER_CATALOG=clutter,
               ICL009_WORK_ROOT=resources, ICL009_RESOURCE_ROOT=resources,
               ICL009_SINGLE_PROFILE=resources / "profile.json",
               ICL009_TARGET_CATALOG=resources / "icl009_target_catalog.json",
               ICL009_ROBODOJO_ROOT=robodojo, ICL009_REFERENCE_ROOT=output / "bundle/layouts")
    for split in manifest["reference_episodes"]:
        metadata = output / "bundle/layouts" / split / "layout.meta.json"
        data = json.loads(metadata.read_text())
        if "clutter_catalog" in data:
            data["clutter_catalog"] = str(clutter)
        if "hard_distractors" in data:
            data["hard_distractors"]["catalog"] = str(clutter)
        metadata.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (output / "runtime.env").write_text("".join(f"export {key}={shlex.quote(str(value))}\n"
                                                   for key, value in sorted(env.items())), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--check", action="store_true", help="verify the bundle and tracked layouts only")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--robodojo-root", type=Path)
    parser.add_argument("--official-assets", type=Path)
    parser.add_argument("--clutter-catalog", type=Path)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    verify(args.bundle, manifest)
    if args.check:
        print("ICL009 bundle and both reference layouts verified")
        return
    paths = (args.output, args.robodojo_root, args.official_assets, args.clutter_catalog)
    if any(p is None for p in paths):
        parser.error("preparation requires --output, --robodojo-root, --official-assets and --clutter-catalog")
    prepare(args.bundle, manifest, *(p.resolve() for p in paths))
    print(args.output / "runtime.env")


if __name__ == "__main__":
    main()
