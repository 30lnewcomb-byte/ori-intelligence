"""Lightweight generated training and held-out data for Ori 3D."""

import json


CAD_SYSTEM_PROMPT = (
    'Return one compact JSON object with an "operations" array. '
    'Each operation is an object with a "kind" string. '
    'cube: {"kind":"cube","size":[x,y,z],"center":true}. '
    'cylinder: {"kind":"cylinder","radius":r,"height":h,"center":true}. '
    'sphere: {"kind":"sphere","radius":r}. '
    'union or difference: {"kind":"union","shapes":[...]}. '
    'translate or rotate: {"kind":"translate","value":[x,y,z],"shape":...}. '
    'Use JSON commas and colons exactly; preserve all numeric dimensions. '
    'No prose, Markdown, or code fences.'
)


def cad_task_prefix(prompt: str) -> str:
    """Keep the schema reminder next to the generation boundary."""
    return f"User: {prompt.strip()}\nCAD schema: {CAD_SYSTEM_PROMPT}\nOri:"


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

    # Additional manufacturable geometry primitives and finishing operations.
    for radius in (6, 9, 14, 18):
        add([
            f"Create a sphere with radius {radius} mm.",
            f"Make a solid ball, {radius} millimeters in radius.",
            f"Generate a spherical solid with a {radius} mm radius.",
        ], [{"kind": "sphere", "radius": radius}])

    for radius1, radius2, height in [
        (10, 4, 20), (12, 5, 28), (7, 14, 24), (16, 8, 36),
    ]:
        add([
            f"Create a tapered cone with bottom radius {radius1} mm, top radius {radius2} mm, and height {height} mm.",
            f"Model a conical frustum, {radius1} mm base radius and {radius2} mm top radius, {height} mm tall.",
        ], [{
            "kind": "cone",
            "radius1": radius1,
            "radius2": radius2,
            "height": height,
            "center": True,
        }])

    l_profiles = [
        (20, 15, 8, 5),
        (28, 18, 10, 6),
        (32, 22, 12, 8),
    ]
    for width, height, arm, thickness in l_profiles:
        points = [
            [-width / 2, -height / 2],
            [width / 2, -height / 2],
            [width / 2, -height / 2 + thickness],
            [-width / 2 + arm, -height / 2 + thickness],
            [-width / 2 + arm, height / 2],
            [-width / 2, height / 2],
        ]
        add([
            f"Create an L-shaped profile {width} by {height} mm with {arm} mm width on the upright and {thickness} mm material, extruded 6 mm.",
            f"Extrude an L-shaped polygon, overall {width} by {height} mm, to a 6 mm depth.",
        ], [{
            "kind": "extruded_polygon",
            "points": points,
            "height": 6,
            "center": True,
        }])

    for radius in (1, 1.5, 2):
        for x, y, z in ((24, 18, 12), (30, 20, 10), (36, 24, 16)):
            add([
                f"Create a {x} by {y} by {z} mm box with {radius} mm rounded edges.",
                f"Fillet every edge of a {x}x{y}x{z} mm block with radius {radius} mm.",
            ], [{
                "kind": "fillet",
                "radius": radius,
                "shape": {"kind": "cube", "size": [x, y, z], "center": True},
            }])

    for distance in (0.8, 1, 1.5):
        for x, y, z in ((26, 18, 10), (32, 22, 14), (40, 24, 12)):
            add([
                f"Create a {x} by {y} by {z} mm block with a {distance} mm chamfer on every edge.",
                f"Chamfer all edges of a {x}x{y}x{z} mm block by {distance} mm.",
            ], [{
                "kind": "chamfer",
                "distance": distance,
                "shape": {"kind": "cube", "size": [x, y, z], "center": True},
            }])

    # Targeted numeric/schema reinforcement. The previous held-out run showed
    # malformed cube dimensions and confused primitive fields, so add many
    # fresh, compiler-valid primitive plans with varied numeric combinations.
    for width, depth, height in [
        (19, 11, 3), (21, 13, 5), (23, 15, 7), (25, 17, 9),
        (27, 19, 11), (29, 21, 13), (31, 23, 15), (33, 25, 17),
        (35, 27, 19), (37, 29, 21), (39, 31, 23), (41, 33, 25),
        (43, 35, 27), (47, 37, 29), (49, 39, 31), (55, 41, 11),
        (57, 43, 13), (61, 45, 15), (63, 47, 17), (65, 49, 19),
        (67, 51, 21), (69, 53, 23), (73, 55, 25), (75, 57, 27),
        (77, 59, 29),
    ]:
        add([
            f"Create a centered box with exact X dimension {width} mm, Y dimension {depth} mm, and Z dimension {height} mm.",
            f"Build one rectangular prism: X={width} mm, Y={depth} mm, Z={height} mm.",
            f"Make a cuboid measuring {width} mm wide, {depth} mm deep, and {height} mm tall.",
        ], [{"kind": "cube", "size": [width, depth, height], "center": True}])

    for radius, height in [
        (5, 13), (8, 19), (10, 27), (13, 33), (15, 37), (17, 43),
        (19, 47), (21, 53), (23, 59), (25, 61), (27, 67), (29, 71),
        (31, 73), (33, 79), (35, 83), (37, 89), (39, 97), (41, 101),
    ]:
        add([
            f"Create a centered cylinder with radius {radius} mm and height {height} mm.",
            f"Make a cylindrical solid: radius {radius} mm, height {height} mm.",
        ], [{"kind": "cylinder", "radius": radius, "height": height, "center": True}])

    for radius in (5, 8, 10, 12, 15, 17, 20, 23, 25, 27, 31, 33, 35, 37):
        add([
            f"Create a sphere with radius {radius} mm.",
            f"Make one solid ball whose radius is exactly {radius} millimeters.",
            f"Generate a spherical solid of radius {radius} mm.",
        ], [{"kind": "sphere", "radius": radius}])

    for radius1, radius2, height in [
        (5, 2, 13), (8, 3, 17), (9, 4, 21), (11, 6, 23), (13, 7, 29),
        (15, 8, 31), (17, 9, 35), (19, 10, 39), (21, 11, 43), (23, 12, 47),
    ]:
        add([
            f"Create a centered cone with base radius {radius1} mm, top radius {radius2} mm, and height {height} mm.",
            f"Build a tapered solid: bottom radius {radius1} mm, upper radius {radius2} mm, height {height} mm.",
        ], [{
            "kind": "cone",
            "radius1": radius1,
            "radius2": radius2,
            "height": height,
            "center": True,
        }])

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
        ("Create a sphere with radius 11 mm.",
         [{"kind": "sphere", "radius": 11}]),
        ("Make a tapered cone with 12 mm base radius, 4 mm top radius, and 25 mm height.",
         [{"kind": "cone", "radius1": 12, "radius2": 4, "height": 25, "center": True}]),
        ("Extrude an L-shaped six-vertex outline to 7 mm.",
         [{"kind": "extruded_polygon", "points": [[-18, -14], [18, -14], [18, -6], [-9, -6], [-9, 14], [-18, 14]], "height": 7, "center": True}]),
        ("Fillet every edge of a 27 by 19 by 11 mm block with a 0.75 mm radius.",
         [{"kind": "fillet", "radius": 0.75, "shape": {"kind": "cube", "size": [27, 19, 11], "center": True}}]),
        ("Chamfer every edge of a 28 by 16 by 8 mm block by 1 mm.",
         [{"kind": "chamfer", "distance": 1, "shape": {"kind": "cube", "size": [28, 16, 8], "center": True}}]),
    ]
    return [(prompt, _cad_plan(operations)) for prompt, operations in specs]
