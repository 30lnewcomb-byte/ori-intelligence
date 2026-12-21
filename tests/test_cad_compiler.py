import unittest

from tensorflow_core.cad_compiler import compile_cad_plan, validate_cad_solid_plan
from tensorflow_core.cad_plan_validation import validate_cad_plan


class CadCompilerTests(unittest.TestCase):
    def test_compiles_cube(self):
        source = compile_cad_plan({
            "operations": [{"kind": "cube", "size": [10, 20, 30]}]
        })
        self.assertIn("cube([10, 20, 30], center=true);", source)

    def test_compiles_cylinder(self):
        source = compile_cad_plan({
            "operations": [{"kind": "cylinder", "radius": 4, "height": 12, "center": False}]
        })
        self.assertIn("cylinder(r=4, h=12, center=false);", source)

    def test_compiles_mesh(self):
        source = compile_cad_plan({
            "operations": [{
                "kind": "mesh",
                "vertices": [[0, 0, 0], [10, 0, 0], [0, 10, 0]],
                "triangles": [[0, 1, 2]],
            }]
        })
        self.assertIn("polyhedron(", source)
        self.assertIn("[0, 1, 2]", source)

    def test_rejects_boolean_dimensions(self):
        with self.assertRaisesRegex(ValueError, "finite positive"):
            compile_cad_plan({
                "operations": [{"kind": "cube", "size": [True, 10, 10]}]
            })

    def test_rejects_non_finite_dimensions(self):
        with self.assertRaisesRegex(ValueError, "finite positive"):
            compile_cad_plan({
                "operations": [{"kind": "cube", "size": [float("inf"), 10, 10]}]
            })

    def test_rejects_integer_too_large_for_finite_float(self):
        with self.assertRaisesRegex(ValueError, "finite positive"):
            compile_cad_plan({
                "operations": [{"kind": "cube", "size": [10 ** 10000, 10, 10]}]
            })

    def test_rejects_out_of_range_mesh_index(self):
        with self.assertRaisesRegex(ValueError, "outside the vertex list"):
            compile_cad_plan({
                "operations": [{
                    "kind": "mesh",
                    "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                    "triangles": [[0, 1, 3]],
                }]
            })

    def test_rejects_repeated_mesh_vertex(self):
        with self.assertRaisesRegex(ValueError, "cannot repeat"):
            compile_cad_plan({
                "operations": [{
                    "kind": "mesh",
                    "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
                    "triangles": [[0, 1, 1]],
                }]
            })

    def test_rejects_unknown_operation(self):
        with self.assertRaisesRegex(ValueError, "Unsupported CAD operation"):
            compile_cad_plan({"operations": [{"kind": "sphere", "radius": 10}]})

    def test_compiles_nested_transform(self):
        source = compile_cad_plan({
            "operations": [{
                "kind": "translate",
                "value": [1, 2, 3],
                "shape": {"kind": "cube", "size": [2, 2, 2]},
            }]
        })
        self.assertIn("translate([1, 2, 3])", source)
        self.assertIn("cube([2, 2, 2]", source)

    def test_rejects_deep_nesting(self):
        shape = {"kind": "cube", "size": [1, 1, 1]}
        for _ in range(18):
            shape = {"kind": "translate", "value": [0, 0, 0], "shape": shape}
        with self.assertRaisesRegex(ValueError, "nesting is too deep"):
            compile_cad_plan({"operations": [shape]})

    def test_rejects_excessive_total_operations_across_groups(self):
        union = {
            "kind": "union",
            "shapes": [{"kind": "cube", "size": [1, 1, 1]} for _ in range(128)],
        }
        with self.assertRaisesRegex(ValueError, "more than 128 total operations"):
            compile_cad_plan({"operations": [union]})

    def test_rejects_excessive_total_mesh_vertices(self):
        first_mesh = {
            "kind": "mesh",
            "vertices": [[i, 0, 0] for i in range(2500)],
            "triangles": [[0, 1, 2]],
        }
        second_mesh = {
            "kind": "mesh",
            "vertices": [[i, 1, 0] for i in range(2501)],
            "triangles": [[0, 1, 2]],
        }
        with self.assertRaisesRegex(ValueError, "total mesh vertices"):
            compile_cad_plan({"operations": [first_mesh, second_mesh]})

    def test_rejects_excessive_total_mesh_faces(self):
        faces = [[0, 1, 2] for _ in range(5001)]
        mesh = {
            "kind": "mesh",
            "vertices": [[0, 0, 0], [1, 0, 0], [0, 1, 0]],
            "triangles": faces,
        }
        with self.assertRaisesRegex(ValueError, "total mesh faces"):
            compile_cad_plan({"operations": [mesh, mesh]})

    def test_rejects_excessive_total_operations_across_sibling_roots(self):
        roots = [{"kind": "cube", "size": [1, 1, 1]} for _ in range(128)]
        roots[0] = {
            "kind": "union",
            "shapes": [{"kind": "cube", "size": [1, 1, 1]}],
        }
        with self.assertRaisesRegex(ValueError, "more than 128 total operations"):
            compile_cad_plan({"operations": roots})


    def test_rejects_open_mesh_as_non_solid(self):
        plan = {
            "operations": [{
                "kind": "mesh",
                "vertices": [[-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0], [0, 0, 15]],
                "triangles": [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
            }]
        }
        compile_cad_plan(plan)
        with self.assertRaisesRegex(ValueError, "not closed"):
            validate_cad_solid_plan(plan)


    def test_rejects_zero_volume_closed_mesh(self):
        # A tetrahedron topology flattened into one plane is closed and has
        # non-degenerate faces, but it encloses no printable solid volume.
        plan = {
            "operations": [{
                "kind": "mesh",
                "vertices": [[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]],
                "triangles": [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]],
            }]
        }
        compile_cad_plan(plan)
        with self.assertRaisesRegex(ValueError, "zero volume"):
            validate_cad_solid_plan(plan)


if __name__ == "__main__":
    unittest.main()


    def test_expanded_primitives_and_finishing_operations_validate(self):
        plans = [
            {"operations": [{"kind": "sphere", "radius": 11}]},
            {"operations": [{"kind": "cone", "radius1": 12, "radius2": 4, "height": 25}]},
            {"operations": [{"kind": "extruded_polygon", "points": [[-18, -14], [18, -14], [18, -6], [-9, -6], [-9, 14], [-18, 14]], "height": 7}]},
            {"operations": [{"kind": "fillet", "radius": 1, "shape": {"kind": "cube", "size": [24, 18, 12]}}]},
            {"operations": [{"kind": "chamfer", "distance": 1, "shape": {"kind": "cube", "size": [28, 16, 8]}}]},
        ]
        for plan in plans:
            with self.subTest(plan=plan):
                validate_cad_plan(plan)
                validate_cad_solid_plan(plan)

    def test_rejects_self_intersecting_extruded_polygon(self):
        plan = {"operations": [{
            "kind": "extruded_polygon",
            "points": [[0, 0], [10, 10], [0, 10], [10, 0]],
            "height": 5,
        }]}
        with self.assertRaisesRegex(ValueError, "self-intersect"):
            validate_cad_plan(plan)

    def test_rejects_zero_radius_sphere_and_degenerate_cone(self):
        with self.assertRaisesRegex(ValueError, "sphere.radius"):
            validate_cad_plan({"operations": [{"kind": "sphere", "radius": 0}]})
        with self.assertRaisesRegex(ValueError, "At least one cone radius"):
            validate_cad_plan({"operations": [{"kind": "cone", "radius1": 0, "radius2": 0, "height": 10}]})
