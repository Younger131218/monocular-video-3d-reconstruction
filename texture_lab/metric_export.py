"""Export a separate metric Bridge OBJ using one measured reference segment."""

import argparse
import json
import math
import shutil
from pathlib import Path


def reference_length(obj, vertices):
    """Use Wavefront's 1-based v indices, independent of vt and vn lines."""
    if len(vertices) != 2 or min(vertices) < 1 or vertices[0] == vertices[1]:
        raise ValueError("Select two distinct positive OBJ vertex indices")
    points = []
    index = 0
    with obj.open("rb") as stream:
        for line in stream:
            if line.startswith(b"v "):
                index += 1
                if index in vertices:
                    points.append(tuple(map(float, line.split()[1:4])))
                    if len(points) == 2:
                        break
    if len(points) != 2 or any(len(p) != 3 for p in points):
        raise ValueError("Reference endpoints missing from OBJ")
    length = math.dist(*points)
    if not math.isfinite(length) or length <= 0:
        raise ValueError("Reference vertices must have distinct finite positions")
    return length


def export(model, output, vertices, meters):
    """Scale the positions of a Bridge Model folder. Keep its UVs and materials unchanged."""
    model, output = model.resolve(strict=True), output.resolve()
    if output.is_relative_to(model) or output.exists():
        raise ValueError("Use a fresh directory outside the source model")
    if not math.isfinite(meters) or meters <= 0:
        raise ValueError("Reference length in meters must be positive and finite")
    obj, mtl = model / "roof.obj", model / "roof.mtl"
    length = reference_length(obj, vertices)
    factor = meters / length
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("Invalid metric scale")
    files = [mtl]
    for line in mtl.read_text(encoding="ascii").splitlines():
        if line.startswith("map_Kd "):
            name = line.split(maxsplit=1)[1].strip()
            path = model / name
            if (
                name != path.name
                or path.suffix.lower() != ".png"
                or path.resolve(strict=True).parent != model
            ):
                raise ValueError("Expected a local Bridge PNG texture")
            files.append(path)
    output.mkdir(parents=True)
    for path in files:
        shutil.copyfile(path, output / path.name)
    target = output / obj.name
    with obj.open("rb") as src, target.open("xb") as dst:
        for line in src:
            if line.startswith(b"v "):
                xyz = [float(value) * factor for value in line.split()[1:]]
                if len(xyz) != 3 or not all(map(math.isfinite, xyz)):
                    raise ValueError(
                        "Expected three finite coordinates per Bridge vertex"
                    )
                line = (
                    "v " + " ".join(format(value, ".17g") for value in xyz) + "\n"
                ).encode("ascii")
            dst.write(line)
    check = reference_length(target, vertices)
    if not math.isclose(check, meters, rel_tol=1e-8):
        raise ValueError("Exported reference failed length verification")
    info = dict(
        vertices=vertices,
        original_length=length,
        reference_meters=meters,
        meters_per_obj_unit=factor,
        verified_meters=check,
    )
    (output / "metric.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="Bridge Model directory containing roof.obj"
    )
    parser.add_argument("output", type=Path, help="Fresh output directory")
    parser.add_argument(
        "--vertices",
        type=int,
        nargs=2,
        required=True,
        help="Two OBJ vertex indices (1-based)",
    )
    parser.add_argument(
        "--meters",
        type=float,
        required=True,
        help="Measured straight-line distance in meters",
    )
    print(json.dumps(export(**vars(parser.parse_args())), indent=2))
