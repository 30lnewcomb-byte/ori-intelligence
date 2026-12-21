"""Shared, side-effect-free validation for Ori's structured CAD plan format."""
from __future__ import annotations

import math
from typing import Any

MAX_OPERATIONS = 96
MAX_DEPTH = 10
MAX_MESH_VERTICES = 4000
MAX_MESH_FACES = 8000
MAX_DIMENSION_MM = 1000.0

def finite_number(value: Any) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (OverflowError, TypeError, ValueError):
        return False
    return math.isfinite(numeric) and abs(numeric) <= MAX_DIMENSION_MM


def _orientation(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    eps = 1e-9
    o1, o2 = _orientation(a, b, c), _orientation(a, b, d)
    o3, o4 = _orientation(c, d, a), _orientation(c, d, b)

    def on_segment(p, q, r):
        return (
            min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
            and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps
        )

    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    return (
        (abs(o1) <= eps and on_segment(a, c, b))
        or (abs(o2) <= eps and on_segment(a, d, b))
        or (abs(o3) <= eps and on_segment(c, a, d))
        or (abs(o4) <= eps and on_segment(c, b, d))
    )


def validate_polygon(points: Any) -> None:
    if not isinstance(points, list) or not 3 <= len(points) <= 64:
        raise ValueError("extruded_polygon.points must contain 3 to 64 vertices.")

    normalized: list[tuple[float, float]] = []
    for point in points:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or not all(finite_number(value) for value in point)
        ):
            raise ValueError("Each polygon point must contain two finite, bounded numbers.")
        normalized.append((float(point[0]), float(point[1])))

    if len(set(normalized)) != len(normalized):
        raise ValueError("Polygon vertices must not repeat.")
    area_twice = sum(
        normalized[i][0] * normalized[(i + 1) % len(normalized)][1]
        - normalized[(i + 1) % len(normalized)][0] * normalized[i][1]
        for i in range(len(normalized))
    )

    vertex_count = len(normalized)
    for i in range(vertex_count):
        a, b = normalized[i], normalized[(i + 1) % vertex_count]
        if math.dist(a, b) <= 1e-8:
            raise ValueError("Polygon edges must have non-zero length.")
        for j in range(i + 1, vertex_count):
            # Adjacent edges share one endpoint by design; skip them.
            if j == i or j == (i + 1) % vertex_count or (j + 1) % vertex_count == i:
                continue
            c, d = normalized[j], normalized[(j + 1) % vertex_count]
            if _segments_intersect(a, b, c, d):
                raise ValueError("Polygon outline must not self-intersect.")
    if abs(area_twice) <= 1e-8:
        raise ValueError("Polygon area must be non-zero.")



def validate_cad_plan(plan: dict[str, Any]) -> None:
    """Validate the finite parametric CAD language before calling OpenCascade."""
    if not isinstance(plan, dict) or set(plan) != {"operations"}:
        raise ValueError("A CAD plan must contain only an operations array.")
    operations = plan.get("operations")
    if not isinstance(operations, list) or not 1 <= len(operations) <= 32:
        raise ValueError("A CAD plan must contain between 1 and 32 top-level operations.")

    count = 0
    total_vertices = 0
    total_faces = 0

    def vector3(value: Any, field: str, positive: bool = False) -> None:
        if not (
            isinstance(value, list)
            and len(value) == 3
            and all(finite_number(component) for component in value)
        ):
            raise ValueError(f"{field} must contain three finite, bounded numbers.")
        if positive and any(float(component) <= 0 for component in value):
            raise ValueError(f"{field} dimensions must be positive.")

    def visit(shape: Any, depth: int = 0) -> None:
        nonlocal count, total_vertices, total_faces
        if depth > MAX_DEPTH:
            raise ValueError("CAD plan nesting is too deep.")
        if not isinstance(shape, dict) or not isinstance(shape.get("kind"), str):
            raise ValueError("Every CAD operation must be an object with a kind.")
        count += 1
        if count > MAX_OPERATIONS:
            raise ValueError("CAD plan contains too many operations.")

        kind = shape["kind"]
        if kind == "cube":
            if set(shape) - {"kind", "size", "center"}:
                raise ValueError("Cube contains unsupported fields.")
            vector3(shape.get("size"), "cube.size", positive=True)
            if not isinstance(shape.get("center", True), bool):
                raise ValueError("cube.center must be true or false.")
            return

        if kind == "cylinder":
            if set(shape) - {"kind", "radius", "height", "center"}:
                raise ValueError("Cylinder contains unsupported fields.")
            if not finite_number(shape.get("radius")) or float(shape["radius"]) <= 0:
                raise ValueError("cylinder.radius must be positive and finite.")
            if not finite_number(shape.get("height")) or float(shape["height"]) <= 0:
                raise ValueError("cylinder.height must be positive and finite.")
            if not isinstance(shape.get("center", True), bool):
                raise ValueError("cylinder.center must be true or false.")
            return

        if kind == "sphere":
            if set(shape) != {"kind", "radius"}:
                raise ValueError("Sphere requires only kind and radius.")
            if not finite_number(shape.get("radius")) or float(shape["radius"]) <= 0:
                raise ValueError("sphere.radius must be positive and finite.")
            return

        if kind == "cone":
            if set(shape) - {"kind", "radius1", "radius2", "height", "center"}:
                raise ValueError("Cone contains unsupported fields.")
            r1, r2, height = shape.get("radius1"), shape.get("radius2"), shape.get("height")
            if not finite_number(r1) or not finite_number(r2) or float(r1) < 0 or float(r2) < 0:
                raise ValueError("Cone radii must be finite and non-negative.")
            if float(r1) <= 0 and float(r2) <= 0:
                raise ValueError("At least one cone radius must be positive.")
            if not finite_number(height) or float(height) <= 0:
                raise ValueError("cone.height must be positive and finite.")
            if not isinstance(shape.get("center", True), bool):
                raise ValueError("cone.center must be true or false.")
            return

        if kind == "extruded_polygon":
            if set(shape) - {"kind", "points", "height", "center"}:
                raise ValueError("Extruded polygon contains unsupported fields.")
            validate_polygon(shape.get("points"))
            if not finite_number(shape.get("height")) or float(shape["height"]) <= 0:
                raise ValueError("extruded_polygon.height must be positive and finite.")
            if not isinstance(shape.get("center", True), bool):
                raise ValueError("extruded_polygon.center must be true or false.")
            return

        if kind in {"fillet", "chamfer"}:
            expected = "radius" if kind == "fillet" else "distance"
            if set(shape) != {"kind", expected, "shape"}:
                raise ValueError(f"{kind} requires kind, {expected}, and shape.")
            value = shape.get(expected)
            if not finite_number(value) or float(value) <= 0:
                raise ValueError(f"{kind}.{expected} must be positive and finite.")
            visit(shape.get("shape"), depth + 1)
            return

        if kind in {"translate", "rotate"}:
            if set(shape) != {"kind", "value", "shape"}:
                raise ValueError(f"{kind} requires only kind, value, and shape.")
            vector3(shape.get("value"), f"{kind}.value")
            visit(shape.get("shape"), depth + 1)
            return

        if kind in {"union", "difference"}:
            if set(shape) != {"kind", "shapes"}:
                raise ValueError(f"{kind} requires only kind and shapes.")
            children = shape.get("shapes")
            minimum_children = 1 if kind == "union" else 2
            if not isinstance(children, list) or not minimum_children <= len(children) <= 32:
                raise ValueError(f"{kind} requires between {minimum_children} and 32 child shapes.")
            for child in children:
                visit(child, depth + 1)
            return

        if kind == "mesh":
            if set(shape) != {"kind", "vertices", "triangles"}:
                raise ValueError("Mesh contains unsupported fields.")
            vertices, triangles = shape.get("vertices"), shape.get("triangles")
            if not isinstance(vertices, list) or not 4 <= len(vertices) <= MAX_MESH_VERTICES:
                raise ValueError("Mesh vertex count is outside the permitted range.")
            if not isinstance(triangles, list) or not 4 <= len(triangles) <= MAX_MESH_FACES:
                raise ValueError("Mesh face count is outside the permitted range.")
            total_vertices += len(vertices)
            total_faces += len(triangles)
            if total_vertices > MAX_MESH_VERTICES or total_faces > MAX_MESH_FACES:
                raise ValueError("CAD plan exceeds the total mesh complexity limit.")
            for vertex in vertices:
                vector3(vertex, "mesh vertex")
            for face in triangles:
                if (
                    not isinstance(face, list)
                    or len(face) != 3
                    or any(not isinstance(index, int) or isinstance(index, bool) for index in face)
                    or any(index < 0 or index >= len(vertices) for index in face)
                    or len(set(face)) != 3
                ):
                    raise ValueError("Mesh contains an invalid triangle.")
            return

        raise ValueError(f"Unsupported CAD operation: {kind!r}")

    for operation in operations:
        visit(operation)

