"""Lightweight generated training and held-out data for Ori 3D."""

import json


def _cad_plan(operations: list[dict]) -> str:
    return json.dumps({"operations": operations}, separators=(",", ":"))


def cad_examples() -> list[tuple[str, str]]:
    """Generate varied, compiler-valid parametric CAD training examples."""
    pairs: list[tuple[str, str]] = []

    def add(prompts: list[str], operations: list[dict]) -> None:
        result = _cad_plan(operations)
        pairs.extend((prompt, result) for prompt in prompts)

    # Dimensional solids: vary all axes rather than teaching one repeated cube.
    for x, y, z in [
        (18, 12, 4), (24, 16, 6), (32, 20, 8), (40, 25, 5),
        (45, 30, 10), (52, 24, 7), (60, 35, 12), (28, 28, 14),
        (72, 42, 9), (36, 18, 3),
    ]:
        shape = [{"kind": "cube", "size": [x, y, z], "center": True}]
        add([
            f"Create a rectangular solid measuring {x} by {y} by {z} millimeters.",
            f"Make a centered box with dimensions {x} x {y} x {z} mm.",
            f"Generate a {x}mm wide, {y}mm deep, {z}mm tall block.",
        ], shape)

    for radius, height in [
        (4, 12), (6, 18), (9, 22), (11, 28), (14, 32),
        (16, 40), (7, 26), (12, 16),
    ]:
        shape = [{"kind": "cylinder", "radius": radius, "height": height, "center": True}]
        add([
            f"Create a cylinder with radius {radius} mm and height {height} mm.",
            f"Make a round post {height} mm tall with a {radius} mm radius.",
        ], shape)

    for size in (8, 14, 22, 30, 38, 46):
        add([
            f"Create a centered cube with {size} mm sides.",
            f"Make a {size} millimeter cube for a 3D print.",
        ], [{"kind": "cube", "size": [size, size, size], "center": True}])

    # Mounting plates with four real through-holes.
    for width, depth, thickness, radius in [
        (48, 32, 5, 2), (60, 40, 6, 3), (72, 48, 8, 3),
        (80, 50, 6, 4), (90, 60, 10, 4), (54, 42, 4, 2.5),
    ]:
        holes = [
            {
                "kind": "translate",
                "value": [x, y, 0],
                "shape": {"kind": "cylinder", "radius": radius, "height": thickness + 2, "center": True},
            }
            for x in (-width / 3, width / 3)
            for y in (-depth / 3, depth / 3)
        ]
        operations = [{
            "kind": "difference",
            "shapes": [
                {"kind": "cube", "size": [width, depth, thickness], "center": True},
                *holes,
            ],
        }]
        add([
            f"Create a {width} by {depth} mm mounting plate, {thickness} mm thick, with four {radius} mm radius through-holes.",
            f"Model a rectangular mounting plate {width}x{depth}x{thickness} mm with four corner holes of radius {radius} mm.",
        ], operations)

    # Washers and hollow tubes use a subtractive inner cylinder.
    for outer, inner, height in [
        (12, 5, 4), (16, 6, 5), (20, 8, 6), (24, 10, 8),
        (10, 4, 3), (18, 7, 10),
    ]:
        add([
            f"Create a washer with outer radius {outer} mm, inner radius {inner} mm, and thickness {height} mm.",
            f"Make a flat ring, {outer} mm outside radius and {inner} mm hole radius, {height} mm tall.",
        ], [{
            "kind": "difference",
            "shapes": [
                {"kind": "cylinder", "radius": outer, "height": height, "center": True},
                {"kind": "cylinder", "radius": inner, "height": height + 2, "center": True},
            ],
        }])

    for outer, inner, height in [
        (10, 7, 30), (14, 10, 45), (18, 13, 55), (8, 5, 24),
    ]:
        add([
            f"Create a hollow tube with outer radius {outer} mm, inner radius {inner} mm, and length {height} mm.",
            f"Model a pipe {height} mm long with a {outer} mm outside radius and {inner} mm inside radius.",
        ], [{
            "kind": "difference",
            "shapes": [
                {"kind": "cylinder", "radius": outer, "height": height, "center": True},
                {"kind": "cylinder", "radius": inner, "height": height + 2, "center": True},
            ],
        }])

    # Right-angle brackets: two intersecting solids in a single union.
    for width, depth, thickness, height in [
        (36, 24, 5, 30), (44, 28, 6, 38), (52, 32, 6, 42),
        (60, 36, 8, 48), (32, 20, 4, 26),
    ]:
        operations = [{
            "kind": "union",
            "shapes": [
                {"kind": "cube", "size": [width, depth, thickness], "center": True},
                {
                    "kind": "translate",
                    "value": [0, (depth - thickness) / 2, height / 2],
                    "shape": {"kind": "cube", "size": [width, thickness, height], "center": True},
                },
            ],
        }]
        add([
            f"Create an L-shaped mounting bracket with a {width} mm wide base, {depth} mm depth, {height} mm upright, and {thickness} mm material.",
            f"Model a right-angle bracket, {width} mm wide and {height} mm high, using {thickness} mm thick walls.",
        ], operations)

    # Open trays and shallow enclosures.
    for width, depth, height, wall in [
        (50, 40, 18, 3), (64, 48, 22, 3), (80, 60, 25, 4), (42, 32, 14, 2),
    ]:
        add([
            f"Create an open-top tray {width} by {depth} by {height} mm with {wall} mm walls.",
            f"Make a rectangular tray with outside dimensions {width}x{depth}x{height} mm and {wall} mm wall thickness.",
        ], [{
            "kind": "difference",
            "shapes": [
                {"kind": "cube", "size": [width, depth, height], "center": True},
                {
                    "kind": "translate",
                    "value": [0, 0, wall],
                    "shape": {"kind": "cube", "size": [width - 2 * wall, depth - 2 * wall, height], "center": True},
                },
            ],
        }])

    # Translation and rotation teach the model to compose transformations.
    for angle, x, y, z, size in [
        (15, 4, 0, 0, 18), (30, 0, 6, 0, 22),
        (45, 0, 0, 8, 26), (90, 5, 5, 0, 14),
    ]:
        add([
            f"Create a {size} mm cube rotated {angle} degrees around the Z axis and translated to {x}, {y}, {z}.",
            f"Place a {size} mm cube at ({x}, {y}, {z}) and rotate it {angle} degrees about Z.",
        ], [{
            "kind": "translate",
            "value": [x, y, z],
            "shape": {
                "kind": "rotate",
                "value": [0, 0, angle],
                "shape": {"kind": "cube", "size": [size, size, size], "center": True},
            },
        }])

    mesh_examples = [
        ("a square pyramid", {
            "operations": [{"kind": "mesh", "vertices": [
                [-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0], [0, 0, 18],
            ], "triangles": [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 3, 2], [0, 2, 1]]}],
        }),
        ("a tetrahedron", {
            "operations": [{"kind": "mesh", "vertices": [
                [0, 0, 14], [-10, -8, 0], [10, -8, 0], [0, 12, 0],
            ], "triangles": [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]}],
        }),
        ("a triangular prism", {
            "operations": [{"kind": "mesh", "vertices": [
                [0, 0, 0], [24, 0, 0], [0, 18, 0],
                [0, 0, 12], [24, 0, 12], [0, 18, 12],
            ], "triangles": [
                [0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1],
                [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0],
            ]}],
        }),
    ]
    for description, plan in mesh_examples:
        serialized = json.dumps(plan, separators=(",", ":"))
        pairs.extend([
            (f"Create {description} as a triangular mesh.", serialized),
            (f"Build {description} from vertices and triangular faces.", serialized),
            (f"Generate a mesh for {description}.", serialized),
        ])

    # Explicit operation vocabulary helps the model learn valid composition.
    vocabulary_plan = _cad_plan([{
        "kind": "difference",
        "shapes": [
            {"kind": "cube", "size": [30, 20, 5], "center": True},
            {"kind": "translate", "value": [0, 0, 0],
             "shape": {"kind": "cylinder", "radius": 3, "height": 7, "center": True}},
        ],
    }])
    pairs.extend([
        ("A CAD difference subtracts later shapes from the first shape.", vocabulary_plan),
        ("Use a union to combine two solids into one part.", _cad_plan([{
            "kind": "union",
            "shapes": [
                {"kind": "cube", "size": [20, 10, 4], "center": True},
                {"kind": "translate", "value": [0, 8, 5],
                 "shape": {"kind": "cube", "size": [20, 4, 10], "center": True}},
            ],
        }])),
    ])
    return pairs


def cad_eval_examples() -> list[tuple[str, str]]:
    """Independent geometry prompts used only for held-out CAD validation."""
    specs = [
        ("Create a 34 by 22 by 6 mm centered rectangular block.",
         [{"kind": "cube", "size": [34, 22, 6], "center": True}]),
        ("Make a cylinder with radius 13 mm and height 36 mm.",
         [{"kind": "cylinder", "radius": 13, "height": 36, "center": True}]),
        ("Create a 66 by 44 mm plate, 7 mm thick, with four 3 mm radius holes.",
         [{"kind": "difference", "shapes": [
             {"kind": "cube", "size": [66, 44, 7], "center": True},
             *[
                 {"kind": "translate", "value": [x, y, 0],
                  "shape": {"kind": "cylinder", "radius": 3, "height": 9, "center": True}}
                 for x in (-22, 22) for y in (-14, 14)
             ],
         ]}]),
        ("Model a washer with 22 mm outer radius, 9 mm inner radius, and 7 mm thickness.",
         [{"kind": "difference", "shapes": [
             {"kind": "cylinder", "radius": 22, "height": 7, "center": True},
             {"kind": "cylinder", "radius": 9, "height": 9, "center": True},
         ]}]),
        ("Create a hollow pipe with 12 mm outer radius, 8 mm inner radius, and 42 mm length.",
         [{"kind": "difference", "shapes": [
             {"kind": "cylinder", "radius": 12, "height": 42, "center": True},
             {"kind": "cylinder", "radius": 8, "height": 44, "center": True},
         ]}]),
        ("Create an open-top 58 by 46 by 20 mm tray with 3 mm walls.",
         [{"kind": "difference", "shapes": [
             {"kind": "cube", "size": [58, 46, 20], "center": True},
             {"kind": "translate", "value": [0, 0, 3],
              "shape": {"kind": "cube", "size": [52, 40, 20], "center": True}},
         ]}]),
        ("Make an L bracket 40 mm wide, 26 mm deep, 34 mm high, with 5 mm material.",
         [{"kind": "union", "shapes": [
             {"kind": "cube", "size": [40, 26, 5], "center": True},
             {"kind": "translate", "value": [0, 10.5, 17],
              "shape": {"kind": "cube", "size": [40, 5, 34], "center": True}},
         ]}]),
        ("Rotate a 16 mm cube 60 degrees around the Z axis.",
         [{"kind": "rotate", "value": [0, 0, 60],
           "shape": {"kind": "cube", "size": [16, 16, 16], "center": True}}]),
        ("Create a pyramid using five vertices and four triangular side faces.",
         [{"kind": "mesh", "vertices": [
             [-12, -12, 0], [12, -12, 0], [12, 12, 0], [-12, 12, 0], [0, 0, 20],
         ], "triangles": [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4], [0, 3, 2], [0, 2, 1]]}]),
        ("Build a union of a 24 mm cube and a translated 10 mm cube.",
         [{"kind": "union", "shapes": [
             {"kind": "cube", "size": [24, 24, 24], "center": True},
             {"kind": "translate", "value": [0, 0, 15],
              "shape": {"kind": "cube", "size": [10, 10, 10], "center": True}},
         ]}]),
    ]
    return [(prompt, _cad_plan(operations)) for prompt, operations in specs]
