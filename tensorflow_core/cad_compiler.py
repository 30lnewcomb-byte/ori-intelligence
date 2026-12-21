"""Pure-Python validation and OpenSCAD compiler for constrained CAD plans."""

from __future__ import annotations

import math
from typing import Any

try:
    from tensorflow_core.cad_plan_validation import validate_cad_plan
except ModuleNotFoundError:
    # Direct script execution from inside tensorflow_core.
    from cad_plan_validation import validate_cad_plan

MAX_OPERATIONS = 128
MAX_MESH_VERTICES = 5000
MAX_MESH_FACES = 10000
MAX_NESTING_DEPTH = 16
MAX_TOTAL_MESH_VERTICES = 5000
MAX_TOTAL_MESH_FACES = 10000


def _is_finite_number(value: Any) -> bool:
    """Reject booleans, NaN, infinity, and integers too large for a float."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def compile_cad_plan(plan: dict[str, Any]) -> str:
    """Compile a validated, size-bounded parametric CAD plan into OpenSCAD."""
    if not isinstance(plan, dict):
        raise ValueError("CAD plan must be an object.")

    operations = plan.get("operations")
    if not isinstance(operations, list) or not operations:
        raise ValueError("CAD plan must contain a non-empty operations list.")
    if len(operations) > MAX_OPERATIONS:
        raise ValueError(f"CAD plan cannot contain more than {MAX_OPERATIONS} operations.")

    operation_count = 0
    total_mesh_vertices = 0
    total_mesh_faces = 0

    def render_shape(op: dict[str, Any], indent: str = "", depth: int = 0) -> list[str]:
        nonlocal operation_count, total_mesh_vertices, total_mesh_faces

        if depth > MAX_NESTING_DEPTH:
            raise ValueError("CAD plan nesting is too deep.")

        operation_count += 1
        if operation_count > MAX_OPERATIONS:
            raise ValueError(f"CAD plan cannot contain more than {MAX_OPERATIONS} total operations.")

        kind = op.get("kind")

        if kind == "cube":
            size = op.get("size")
            center = op.get("center", True)
            if not (
                isinstance(size, list)
                and len(size) == 3
                and all(_is_finite_number(value) and value > 0 for value in size)
            ):
                raise ValueError("cube.size must contain three finite positive numbers.")
            if not isinstance(center, bool):
                raise ValueError("cube.center must be true or false.")
            return [
                f"{indent}cube([{size[0]}, {size[1]}, {size[2]}], center={str(center).lower()});"
            ]

        if kind == "cylinder":
            radius = op.get("radius")
            height = op.get("height")
            center = op.get("center", True)
            if not (
                _is_finite_number(radius)
                and radius > 0
                and _is_finite_number(height)
                and height > 0
            ):
                raise ValueError("cylinder requires finite positive radius and height.")
            if not isinstance(center, bool):
                raise ValueError("cylinder.center must be true or false.")
            return [
                f"{indent}cylinder(r={radius}, h={height}, center={str(center).lower()});"
            ]

        if kind in {"translate", "rotate"}:
            value = op.get("value")
            child = op.get("shape")
            if not (
                isinstance(value, list)
                and len(value) == 3
                and all(_is_finite_number(component) for component in value)
                and isinstance(child, dict)
            ):
                raise ValueError(f"{kind} requires a three-number value and a shape object.")
            body = render_shape(child, indent + "  ", depth + 1)
            return [
                f"{indent}{kind}([{value[0]}, {value[1]}, {value[2]}]) {{",
                *body,
                f"{indent}}}",
            ]

        if kind == "mesh":
            vertices = op.get("vertices")
            triangles = op.get("triangles")
            if not (
                isinstance(vertices, list)
                and 3 <= len(vertices) <= MAX_MESH_VERTICES
                and all(
                    isinstance(vertex, list)
                    and len(vertex) == 3
                    and all(_is_finite_number(component) for component in vertex)
                    for vertex in vertices
                )
            ):
                raise ValueError(
                    f"mesh.vertices must contain 3 to {MAX_MESH_VERTICES} finite 3D points."
                )
            if not (
                isinstance(triangles, list)
                and 1 <= len(triangles) <= MAX_MESH_FACES
                and all(
                    isinstance(face, list)
                    and len(face) == 3
                    and all(isinstance(index, int) and not isinstance(index, bool) for index in face)
                    for face in triangles
                )
            ):
                raise ValueError(
                    f"mesh.triangles must contain 1 to {MAX_MESH_FACES} three-index faces."
                )

            total_mesh_vertices += len(vertices)
            total_mesh_faces += len(triangles)
            if total_mesh_vertices > MAX_TOTAL_MESH_VERTICES:
                raise ValueError(
                    f"CAD plan cannot contain more than {MAX_TOTAL_MESH_VERTICES} total mesh vertices."
                )
            if total_mesh_faces > MAX_TOTAL_MESH_FACES:
                raise ValueError(
                    f"CAD plan cannot contain more than {MAX_TOTAL_MESH_FACES} total mesh faces."
                )

            vertex_count = len(vertices)
            for face in triangles:
                if any(index < 0 or index >= vertex_count for index in face):
                    raise ValueError("mesh triangle index is outside the vertex list.")
                if len(set(face)) != 3:
                    raise ValueError("mesh triangles cannot repeat a vertex.")

            points = ",\n".join(
                f"{indent}  [{vertex[0]}, {vertex[1]}, {vertex[2]}]"
                for vertex in vertices
            )
            faces = ",\n".join(
                f"{indent}  [{face[0]}, {face[1]}, {face[2]}]"
                for face in triangles
            )
            return [
                f"{indent}polyhedron(",
                f"{indent}  points = [",
                points,
                f"{indent}  ],",
                f"{indent}  faces = [",
                faces,
                f"{indent}  ]",
                f"{indent});",
            ]

        if kind in {"union", "difference"}:
            children = op.get("shapes")
            if not (
                isinstance(children, list)
                and 1 <= len(children) <= MAX_OPERATIONS
                and all(isinstance(child, dict) for child in children)
            ):
                raise ValueError(f"{kind} requires a non-empty list of shape objects.")
            body: list[str] = []
            for child in children:
                body.extend(render_shape(child, indent + "  ", depth + 1))
            return [f"{indent}{kind}() {{", *body, f"{indent}}}"]

        raise ValueError(f"Unsupported CAD operation: {kind!r}")

    lines = ["$fn = 48;", ""]
    for operation in operations:
        if not isinstance(operation, dict):
            raise ValueError("Each CAD operation must be an object.")
        lines.extend(render_shape(operation))
        lines.append("")

    return "\n".join(lines).rstrip()

def validate_cad_solid_plan(plan: dict[str, Any]) -> None:
    """Require explicit mesh geometry to be a closed, orientable, non-zero-volume shell."""
    if not isinstance(plan, dict):
        raise ValueError("CAD solid plan must be an object.")
    operations = plan.get("operations")
    if not isinstance(operations, list) or not operations:
        raise ValueError("CAD solid plan must contain operations.")

    def check_shape(shape: dict[str, Any], depth: int = 0) -> None:
        if depth > MAX_NESTING_DEPTH:
            raise ValueError("CAD solid plan nesting is too deep.")
        if not isinstance(shape, dict):
            raise ValueError("Every CAD solid operation must be an object.")
        kind = shape.get("kind")
        if kind == "mesh":
            vertices = shape.get("vertices")
            faces = shape.get("triangles")
            if not isinstance(vertices, list) or not isinstance(faces, list):
                raise ValueError("Mesh solid needs vertices and triangles.")
            if len(faces) < 4:
                raise ValueError("Mesh solid needs at least four triangular faces.")
            if len({tuple(vertex) for vertex in vertices}) != len(vertices):
                raise ValueError("Mesh solid contains duplicate vertex coordinates.")

            edge_faces: dict[tuple[int, int], list[tuple[int, int]]] = {}
            seen_faces: set[tuple[int, int, int]] = set()
            used_vertices: set[int] = set()
            for face_index, face in enumerate(faces):
                if not isinstance(face, list) or len(face) != 3:
                    raise ValueError("Mesh solid faces must be triangles.")
                a, b, c = face
                if any(
                    not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(vertices)
                    for i in face
                ):
                    raise ValueError("Mesh solid face index is outside the vertex list.")
                face_key = tuple(sorted((a, b, c)))
                if face_key in seen_faces:
                    raise ValueError("Mesh solid contains a duplicate triangle.")
                seen_faces.add(face_key)
                used_vertices.update((a, b, c))

                pa, pb, pc = vertices[a], vertices[b], vertices[c]
                u = [pb[i] - pa[i] for i in range(3)]
                v = [pc[i] - pa[i] for i in range(3)]
                cross = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ]
                area_squared = sum(component * component for component in cross)
                if area_squared <= 1e-18:
                    raise ValueError("Mesh solid contains a degenerate triangle.")

                for first, second in ((a, b), (b, c), (c, a)):
                    edge = (min(first, second), max(first, second))
                    direction = 1 if first < second else -1
                    edge_faces.setdefault(edge, []).append((face_index, direction))

            open_edges = [edge for edge, incidents in edge_faces.items() if len(incidents) != 2]
            if open_edges:
                raise ValueError(
                    f"Mesh solid is not closed: {len(open_edges)} edges are not shared by exactly two faces."
                )

            # Adjacent triangles must traverse a shared edge in opposite
            # directions. Propagate face flips so volume is independent of
            # the arbitrary winding chosen by the model.
            adjacency: list[list[tuple[int, int]]] = [[] for _ in faces]
            for incidents in edge_faces.values():
                (left, left_direction), (right, right_direction) = incidents
                flip_required = 1 if left_direction == right_direction else 0
                adjacency[left].append((right, flip_required))
                adjacency[right].append((left, flip_required))

            flips: list[int | None] = [None] * len(faces)
            components: list[list[int]] = []
            for seed in range(len(faces)):
                if flips[seed] is not None:
                    continue
                flips[seed] = 0
                stack = [seed]
                component: list[int] = []
                while stack:
                    current = stack.pop()
                    component.append(current)
                    for neighbor, flip_required in adjacency[current]:
                        expected = int(flips[current]) ^ flip_required
                        if flips[neighbor] is None:
                            flips[neighbor] = expected
                            stack.append(neighbor)
                        elif flips[neighbor] != expected:
                            raise ValueError("Mesh solid is not consistently orientable.")
                components.append(component)

            used_points = [vertices[index] for index in used_vertices]
            spans = [
                max(point[axis] for point in used_points) - min(point[axis] for point in used_points)
                for axis in range(3)
            ]
            scale = math.sqrt(sum(span * span for span in spans))
            minimum_volume = max(scale ** 3 * 1e-12, 1e-18)

            for component in components:
                reference = vertices[faces[component[0]][0]]
                six_times_volume = 0.0
                for face_index in component:
                    a, b, c = faces[face_index]
                    if flips[face_index]:
                        b, c = c, b
                    pa = [vertices[a][axis] - reference[axis] for axis in range(3)]
                    pb = [vertices[b][axis] - reference[axis] for axis in range(3)]
                    pc = [vertices[c][axis] - reference[axis] for axis in range(3)]
                    cross = [
                        pb[1] * pc[2] - pb[2] * pc[1],
                        pb[2] * pc[0] - pb[0] * pc[2],
                        pb[0] * pc[1] - pb[1] * pc[0],
                    ]
                    six_times_volume += sum(pa[axis] * cross[axis] for axis in range(3))
                if abs(six_times_volume) / 6.0 <= minimum_volume:
                    raise ValueError("Mesh solid encloses zero volume.")

            return
        if kind in {"translate", "rotate", "fillet", "chamfer"}:
            check_shape(shape.get("shape"), depth + 1)
        elif kind in {"union", "difference"}:
            children = shape.get("shapes")
            if not isinstance(children, list) or not children:
                raise ValueError(f"{kind} solid needs child shapes.")
            for child in children:
                check_shape(child, depth + 1)
        elif kind not in {"cube", "cylinder", "sphere", "cone", "extruded_polygon"}:
            raise ValueError(f"Unsupported solid operation: {kind!r}")

    for operation in operations:
        check_shape(operation)

