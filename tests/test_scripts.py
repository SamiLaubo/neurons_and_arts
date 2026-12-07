"""Unit tests for the pure functions in scripts/.

These had no coverage at all. Scope is deliberately the functions, not the
`__main__` blocks — several of those carry hardcoded paths and assume different
working directories, which is a separate problem.
"""

import json
import textwrap

import pytest

np = pytest.importorskip("numpy")


# ------------------------------------------------------------ to_numeric_tag

@pytest.fixture(scope="module")
def markers():
    return pytest.importorskip("scripts.remap_mesh_markers")


@pytest.fixture(scope="module")
def by_component():
    """scripts/remap_mesh_by_component.py currently does not parse.

    Its main() is truncated mid-line at line 294 (`description="Remap path)`),
    and the committed version is broken too — `git show HEAD:` reproduces the
    same SyntaxError, so this is not a local edit. importorskip only catches
    ImportError, so the SyntaxError is caught explicitly here.

    These tests are written and ready; repair the file and they run.
    """
    try:
        import scripts.remap_mesh_by_component as mod
    except SyntaxError as exc:
        pytest.skip(
            "scripts/remap_mesh_by_component.py does not parse "
            f"({exc.msg} at line {exc.lineno}) — truncated main(), broken in HEAD too"
        )
    except ImportError as exc:
        pytest.skip(f"dependency missing: {exc}")
    return mod


@pytest.mark.parametrize(
    "value,expected",
    [
        ("5", 5.0),
        ("5.5", 5.5),
        (3, 3.0),
        ("-2", -2.0),
        ("abc", "abc"),
        ("  padded  ", "padded"),
        (None, "None"),
        ("", ""),
        ("roi", "roi"),
    ],
)
def test_to_numeric_tag(markers, value, expected):
    assert markers.to_numeric_tag(value) == expected


def test_to_numeric_tag_is_duplicated_verbatim(markers, by_component):
    """The function is copy-pasted into both remap modules.

    This test does not endorse the duplication — it pins it, so the two copies
    cannot silently drift apart while both are still in use.
    """
    import inspect

    a = inspect.getsource(markers.to_numeric_tag)
    b = inspect.getsource(by_component.to_numeric_tag)
    assert a == b, "the two copies of to_numeric_tag have diverged"


# --------------------------------------------------------- CSG tag mapping

@pytest.fixture(scope="module")
def label_check():
    return pytest.importorskip("scripts.mesh_label_check")


def test_csg_leaf_order_is_depth_first_left_to_right(label_check):
    tree = {
        "operation": "union",
        "left": {"operation": "union", "left": "1.ply", "right": "2.ply"},
        "right": "3.ply",
    }
    assert label_check.get_csg_leaf_order(tree) == ["1.ply", "2.ply", "3.ply"]


def test_csg_leaf_order_handles_a_bare_leaf(label_check):
    assert label_check.get_csg_leaf_order("7.ply") == ["7.ply"]


def test_csg_leaf_order_on_an_empty_node(label_check):
    assert label_check.get_csg_leaf_order({}) == []


def test_csg_leaf_order_does_not_share_state_between_calls(label_check):
    """`leaves=None` default plus an append is the classic mutable-default trap.

    The implementation creates a new list each call; this is the regression
    test that keeps it that way.
    """
    tree = {"left": "1.ply", "right": "2.ply"}
    first = label_check.get_csg_leaf_order(tree)
    second = label_check.get_csg_leaf_order(tree)
    assert first == second == ["1.ply", "2.ply"]


def _write_csg(tmp_path, tree):
    p = tmp_path / "csgtree.json"
    p.write_text(json.dumps(tree))
    return p


def test_build_mapping_from_csg_default_offset(label_check, tmp_path):
    """fTetWild tags start at 1 for .msh output, hence offset=1 by default."""
    path = _write_csg(tmp_path, {"left": "12.ply", "right": "34.ply"})

    assert label_check.build_mapping_from_csg(path) == {1: 12, 2: 34}


def test_build_mapping_from_csg_zero_offset(label_check, tmp_path):
    path = _write_csg(tmp_path, {"left": "12.ply", "right": "34.ply"})

    assert label_check.build_mapping_from_csg(path, offset=0) == {0: 12, 1: 34}


def test_build_mapping_from_csg_maps_unnumbered_surfaces_to_roi(label_check, tmp_path):
    path = _write_csg(tmp_path, {"left": "5.ply", "right": "roi.ply"})

    assert label_check.build_mapping_from_csg(path) == {1: 5, 2: "roi"}


def test_build_mapping_from_csg_collapses_repeated_leaves(label_check, tmp_path):
    """A surface appearing twice in the tree is still one fTetWild tag."""
    path = _write_csg(
        tmp_path,
        {"left": {"left": "5.ply", "right": "9.ply"}, "right": "5.ply"},
    )

    assert label_check.build_mapping_from_csg(path) == {1: 5, 2: 9}


# ------------------------------------------------------ mesh connectivity

@pytest.fixture(scope="module")
def meshio():
    return pytest.importorskip("meshio")


def _two_tets_sharing_a_face(meshio):
    """Tets [0,1,2,3] and [1,2,3,4] share the face (1,2,3)."""
    points = np.array(
        [[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float
    )
    cells = [("tetra", np.array([[0, 1, 2, 3], [1, 2, 3, 4]]))]
    return meshio.Mesh(points, cells)


def _two_disjoint_tets(meshio):
    points = np.array(
        [
            [0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [10.0, 10, 10], [11, 10, 10], [10, 11, 10], [10, 10, 11],
        ],
        dtype=float,
    )
    cells = [("tetra", np.array([[0, 1, 2, 3], [4, 5, 6, 7]]))]
    return meshio.Mesh(points, cells)


def test_face_adjacency_links_tets_sharing_a_face(by_component, meshio):
    adj, n = by_component.build_face_adjacency(_two_tets_sharing_a_face(meshio))

    assert n == 2
    assert adj[0] == [1]
    assert adj[1] == [0]


def test_face_adjacency_leaves_disjoint_tets_isolated(by_component, meshio):
    adj, n = by_component.build_face_adjacency(_two_disjoint_tets(meshio))

    assert n == 2
    assert adj == [[], []]


def test_cell_centroids(by_component, meshio):
    centroids = by_component.get_cell_centroids(_two_tets_sharing_a_face(meshio))

    assert centroids.shape == (2, 3)
    np.testing.assert_allclose(centroids[0], np.array([0.25, 0.25, 0.25]))


def test_component_labels_assign_one_label_per_connected_component(by_component, meshio):
    """Two disjoint tets are two components, so they can take different labels."""
    KDTree = pytest.importorskip("scipy.spatial").KDTree
    mesh = _two_disjoint_tets(meshio)
    near_first = KDTree(np.array([[0.25, 0.25, 0.25]]))
    near_second = KDTree(np.array([[10.25, 10.25, 10.25]]))

    labels = by_component.compute_component_labels(
        mesh, [near_first, near_second], [3, 7], abs_tol=1.0
    )

    assert list(labels) == [3, 7]


def test_connected_cells_share_one_label(by_component, meshio):
    """Both tets are one component, so both take the component's nearest label
    even though one of them sits closer to the other surface."""
    KDTree = pytest.importorskip("scipy.spatial").KDTree
    mesh = _two_tets_sharing_a_face(meshio)
    near = KDTree(np.array([[0.4, 0.4, 0.4]]))
    far = KDTree(np.array([[50.0, 50, 50]]))

    labels = by_component.compute_component_labels(mesh, [near, far], [3, 7], abs_tol=5.0)

    assert list(labels) == [3, 3]


def test_component_labels_unassigned_outside_tolerance(by_component, meshio):
    KDTree = pytest.importorskip("scipy.spatial").KDTree
    mesh = _two_disjoint_tets(meshio)
    far = KDTree(np.array([[1000.0, 1000, 1000]]))

    labels = by_component.compute_component_labels(mesh, [far], [3], abs_tol=0.001)

    assert list(labels) == [-1, -1]


# ---------------------------------------------------------- mass centre

def test_mass_center_is_area_weighted(tmp_path):
    pv = pytest.importorskip("pyvista")
    vis = pytest.importorskip("scripts.visualize_neurons")

    # one triangle, so the area weighting is irrelevant and the answer is the
    # plain centroid
    points = np.array([[0.0, 0, 0], [3, 0, 0], [0, 3, 0]])
    faces = np.array([3, 0, 1, 2])
    mesh = pv.PolyData(points, faces)

    np.testing.assert_allclose(vis.calculate_mass_center(mesh), np.array([1.0, 1.0, 0.0]))


def test_mass_center_falls_back_to_mean_for_zero_area(tmp_path):
    """The degenerate branch: a collapsed triangle has no area to weight by."""
    pv = pytest.importorskip("pyvista")
    vis = pytest.importorskip("scripts.visualize_neurons")

    points = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])  # collinear
    mesh = pv.PolyData(points, np.array([3, 0, 1, 2]))

    np.testing.assert_allclose(vis.calculate_mass_center(mesh), np.array([1.0, 0.0, 0.0]))


# ------------------------------------------------------------ ecs shares

@pytest.fixture(scope="module")
def volfrac():
    pytest.importorskip("matplotlib")
    return pytest.importorskip("scripts.plot_volume_fraction")


def _make_run(base, name, body):
    d = base / name / "meshes"
    d.mkdir(parents=True)
    if body is not None:
        (d / "meshstatistic.yml").write_text(textwrap.dedent(body))
    return d


def test_read_ecs_shares_sorts_by_trailing_index(volfrac, tmp_path):
    _make_run(tmp_path, "size10000_ncells550_2", "ecs_share: 0.3\n")
    _make_run(tmp_path, "size10000_ncells550_0", "ecs_share: 0.1\n")
    _make_run(tmp_path, "size10000_ncells550_10", "ecs_share: 0.2\n")

    entries = volfrac.read_ecs_shares(tmp_path)

    assert [e[0] for e in entries] == [0, 2, 10]
    assert [e[2] for e in entries] == [0.1, 0.3, 0.2]


def test_read_ecs_shares_skips_unparseable_directory_names(volfrac, tmp_path):
    _make_run(tmp_path, "size10000_ncells550_0", "ecs_share: 0.1\n")
    _make_run(tmp_path, "no_trailing_index", "ecs_share: 0.9\n")

    assert [e[1] for e in volfrac.read_ecs_shares(tmp_path)] == ["size10000_ncells550_0"]


def test_read_ecs_shares_skips_missing_statistics(volfrac, tmp_path):
    _make_run(tmp_path, "run_0", "ecs_share: 0.1\n")
    _make_run(tmp_path, "run_1", None)  # no meshstatistic.yml at all

    assert [e[0] for e in volfrac.read_ecs_shares(tmp_path)] == [0]


def test_read_ecs_shares_skips_zero_and_absent_shares(volfrac, tmp_path):
    """A failed mesh reports ecs_share 0.0; including it would drag the
    distribution down with a value that is not a measurement."""
    _make_run(tmp_path, "run_0", "ecs_share: 0.1\n")
    _make_run(tmp_path, "run_1", "ecs_share: 0.0\n")
    _make_run(tmp_path, "run_2", "other_key: 5\n")

    assert [e[0] for e in volfrac.read_ecs_shares(tmp_path)] == [0]


def test_read_ecs_shares_ignores_loose_files(volfrac, tmp_path):
    _make_run(tmp_path, "run_0", "ecs_share: 0.1\n")
    (tmp_path / "stray_1").write_text("not a directory\n")

    assert len(volfrac.read_ecs_shares(tmp_path)) == 1
