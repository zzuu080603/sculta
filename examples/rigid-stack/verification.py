"""Verify a published rigid asset and summarize the evidence for its revision."""
import hashlib
import math
from pathlib import Path
import struct

from rigid_glb import read_glb, samples
from stack import validate_animated_asset


def image_digests(doc, data):
    result = []
    for image in doc["images"]:
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        result.append(hashlib.sha256(data[start:start + view["byteLength"]]).digest())
    return result


def pose_tracks(doc, data):
    clips = doc.get("animations") or []
    if len(clips) != 1:
        # `clip, = doc["animations"]` raised "not enough values to unpack",
        # which says nothing about the asset being wrong.
        raise ValueError(f"expected exactly one animation clip, found {len(clips)}")
    clip = clips[0]
    tracks = {}
    for channel in clip["channels"]:
        target = channel["target"]
        name = doc["nodes"][target["node"]]["name"]
        sampler = clip["samplers"][channel["sampler"]]
        key = (name, target["path"])
        if key in tracks:
            raise ValueError(f"duplicate animation track {key}")
        tracks[key] = (samples(doc, data, sampler["input"]), samples(doc, data, sampler["output"]))
    return tracks


def verify_asset(directory, files):
    path = lambda key: directory / files[key]
    validate_animated_asset(path("cad"), path("animated"))
    doc, data = read_glb(path("animated"))
    visual, pixels = read_glb(path("visual"))
    if image_digests(doc, data) != image_digests(visual, pixels):
        raise ValueError("embedded maps differ from the conditioned asset")
    tracks = pose_tracks(doc, data)
    if not tracks or tracks != pose_tracks(*read_glb(path("motion"))):
        raise ValueError("embedded pose samples differ from the supplied BoneDry clip")
    nodes = doc["nodes"]
    roots = [nodes[i] for i in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    times = next(iter(tracks.values()))[0]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("pose times must increase")
    hulls = {}
    for root in roots:
        name = root["name"]
        # bind_clip only creates "children" on a link that actually has
        # UCX_/LOD meshes, so a hull-free moving link raised KeyError here.
        hulls[name] = sum(nodes[i]["name"].startswith("UCX_") for i in root.get("children", []))
        for prop in ("translation", "rotation"):
            stamps, values = tracks[name, prop]
            if stamps != times or len(values) != len(times) or not all(
                    math.isfinite(x) for row in values for x in row):
                raise ValueError(f"invalid sampled pose on {name}")
            if prop == "rotation":
                # A VEC3 track could satisfy the norm check by coincidence, so
                # require four components before trusting it as a quaternion.
                if any(len(q) != 4 for q in values):
                    raise ValueError(f"rotation track on {name} is not a quaternion")
                if any(abs(sum(x*x for x in q)-1) > 1e-5 for q in values):
                    raise ValueError(f"invalid quaternion on {name}")
    return {"maps_preserved": len(doc["images"]), "attached_hulls": hulls,
            "samples_matching_motion_per_link": len(times)}


def verify_preview(path, log):
    with Path(path).open("rb") as stream:
        header = stream.read(24)
    # A file carrying the PNG signature and IHDR but fewer than 24 bytes
    # reached the unpack and raised struct.error, not the documented
    # ValueError; a missing log raised TypeError on the membership test.
    if (len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR"
            or struct.unpack(">II", header[16:24]) != (480, 480)
            or not isinstance(log, str) or "strict=PASS" not in log):
        raise ValueError(f"missing strict 480x480 render at {path}")
