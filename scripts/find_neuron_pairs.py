"""Find pairs of neurons whose neurites come close enough to be worth meshing
together, for the two-cell ephaptic coupling setup of Jaeger & Tveito,
Front. Comput. Neurosci. 20:1755548 (2026).

Run by hand, not part of the Snakemake DAG. With --write_configs it emits
runnable config files with the root ids already filled in, so no id is ever
typed by hand:

    python scripts/find_neuron_pairs.py --cell_neuron_type 23P --top 3 --write_configs
    cd emimesh && snakemake --configfile config_files/neuron_pair/23P_rank0.yml ...

How the search works, and what it cannot see:

The candidate list is the CAVE cell type table (~87k cells inside the
segmentation bounds), which carries ONE point per cell: the soma. So the search
shortlists pairs of cells whose SOMATA are close, then ranks those by the
minimum distance between their skeletons. Two neurons with distant somata whose
axon and dendrite run alongside each other are invisible to this - catching
those would need a spatial search over all skeleton vertices of all cells,
which is a different and much more expensive tool.

The shortlist is bounded by --max_pairs, not by the radius. In dense cortex
nearly every cell has some neighbour within 30 um, so the radius alone leaves
~1.7e8 pairs for 23P; taking the max_pairs closest soma pairs is what makes
the search finite.

Ranking is centerline to centerline: CAVE skeletons are centerlines, so a pair
reported 0.3 um apart has a membrane gap smaller than that by the two process
radii, possibly zero. This ranks candidates - it does not certify contact.
The mesh does.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

from emimesh.cave_query import cached_cell_table, skeleton_vertices_voxels

# MICrONS viewer voxels are (4, 4, 40) nm; skeletons and positions both come in
# those, and every distance this script reports is in nm
VIEWER_RESOLUTION = np.array([4, 4, 40])


def min_skeleton_distance(vertices_a, vertices_b, tree_a=None):
    """Minimum vertex-to-vertex distance between two skeletons, in the units of
    the vertices. A KD-tree on one set queried with the other: O(n log n)
    instead of the O(n^2) full distance matrix, which matters because a
    pyramidal cell skeleton runs to tens of thousands of vertices.

    tree_a: a cKDTree already built over vertices_a. Pass it when one cell
    appears in many pairs - building the tree per pair is what made the first
    version of this script unusable.
    """
    if tree_a is None:
        tree_a = cKDTree(np.asarray(vertices_a, dtype=np.float64))
    distances, _ = tree_a.query(np.asarray(vertices_b, dtype=np.float64), k=1)
    return float(distances.min())


def shortlist_soma_pairs(soma_nm, radius_nm, max_pairs):
    """The max_pairs closest pairs of somata within radius_nm, as (i, j) index
    pairs into soma_nm, nearest first.

    This is the step that bounds the whole search: it decides both how many
    skeletons get downloaded and how many pairs get ranked.
    """
    pairs = cKDTree(soma_nm).query_pairs(r=radius_nm, output_type="ndarray")
    if len(pairs) == 0:
        return []

    d = np.linalg.norm(soma_nm[pairs[:, 0]] - soma_nm[pairs[:, 1]], axis=1)
    order = np.argsort(d)[:max_pairs]
    return [(int(pairs[i, 0]), int(pairs[i, 1])) for i in order]


def rank_pairs(candidates, max_distance_nm, pairs=None, proofread_ids=None,
               resolve_below_nm=None):
    """Rank candidate pairs by how close their skeletons come.

    candidates: {cell_id: {"vertices": (N,3) nm, "soma": (3,) nm}}
    pairs: the (id_a, id_b) to evaluate, from shortlist_soma_pairs. None means
        every combination, which is only sane for a handful of candidates.
    proofread_ids: the subset with a fully extended axon, for the report.
    resolve_below_nm:
        None -> nearest first, by min_distance alone (the original ordering)
        d    -> pairs closer than d are treated as equally touching, because
                the mesh cannot represent a gap that small, and are ordered by
                union_volume_nm3 instead: same contact, cheaper box. Pairs at
                or beyond d keep the distance ordering and sort after them.
                d is the gap the dilate/erode pair actually makes, about
                2 * dx, NOT dx.

    All distances and extents are nm.

    Returns the pairs within max_distance_nm, each {cell_ids, min_distance,
    soma_distance, union_extent_nm, union_volume_nm3, proofread}.
    """
    if pairs is None:
        pairs = itertools.combinations(sorted(candidates), 2)
    if proofread_ids is None:
        proofread_ids = set()

    trees = {}  # one per cell, not one per pair
    ranked = []
    for id_a, id_b in pairs:
        if id_a not in candidates or id_b not in candidates:
            continue
        a, b = candidates[id_a], candidates[id_b]
        if id_a not in trees:
            trees[id_a] = cKDTree(np.asarray(a["vertices"], dtype=np.float64))

        d = min_skeleton_distance(a["vertices"], b["vertices"], tree_a=trees[id_a])
        if d > max_distance_nm:
            continue

        both = np.vstack([a["vertices"], b["vertices"]])
        # what the pair's bounding box would have to span, before the size cap
        # and the segmentation bounds clip it
        extent = both.max(axis=0) - both.min(axis=0)
        ranked.append(
            {
                "cell_ids": (id_a, id_b),
                "min_distance": d,
                "soma_distance": float(np.linalg.norm(a["soma"] - b["soma"])),
                "union_extent_nm": extent,
                # the download and every dense morphology op scale with this,
                # so it is the cost of meshing the pair
                "union_volume_nm3": float(np.prod(extent)),
                "proofread": (id_a in proofread_ids, id_b in proofread_ids),
            }
        )

    if resolve_below_nm is None:
        return sorted(ranked, key=lambda r: r["min_distance"])
    # False sorts before True, so everything inside the resolvable gap comes
    # first, ordered by box volume; the rest keeps the distance ordering.
    return sorted(
        ranked,
        key=lambda r: (
            r["min_distance"] >= resolve_below_nm,
            r["union_volume_nm3"]
            if r["min_distance"] < resolve_below_nm
            else r["min_distance"],
        ),
    )


def write_pair_configs(ranked, output_dir, template_path, prefix="pair"):
    """One runnable config per ranked pair, from a template config.

    Everything but name and cell_ids comes from the template, so the meshing
    parameters stay in one place. Returns the paths written.
    """
    template = yaml.safe_load(Path(template_path).read_text())
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for rank, r in enumerate(ranked):
        cfg = yaml.safe_load(yaml.dump(template))  # deep copy
        name = f"{prefix}_rank{rank}"
        cfg["name"] = f"neuron_pair/{name}"
        cfg["raw"]["cell_ids"] = [int(i) for i in r["cell_ids"]]
        cfg["raw"].pop("cell_idxs", None)
        cfg["raw"].pop("cell_idx", None)

        pf = ", ".join("proofread" if p else "NOT proofread" for p in r["proofread"])
        header = (
            f"# Generated by scripts/find_neuron_pairs.py - do not hand-edit the ids.\n"
            f"# rank {rank} of {len(ranked)}: skeletons {r['min_distance'] * 1e-3:.3f} um apart"
            f" (centerline to centerline), somata {r['soma_distance'] * 1e-3:.2f} um apart.\n"
            f"# Axon proofreading: {pf}. An unproofread axon can be a false merge,\n"
            f"# which looks exactly like apposition.\n"
            f"# Settings come from {Path(template_path).name}; only name and cell_ids differ.\n"
        )
        path = output_dir / f"{name}.yml"
        path.write_text(header + yaml.dump(cfg, default_flow_style=False, sort_keys=False))
        written.append(path)

    return written


def load_skeleton_nm(cell_id, cache_dir):
    """Skeleton vertices in nm, cached on disk: one CAVE query per cell per
    machine, since the shortlist is queried repeatedly across runs."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{int(cell_id)}.npy"
    if cached.exists():
        return np.load(cached)

    vertices = skeleton_vertices_voxels(cell_id) * VIEWER_RESOLUTION
    np.save(cached, vertices)
    return vertices


def proofread_root_ids(cloud_path="minnie65_public", status=("axon_fully_extended",)):
    """Root ids whose axon is fully extended, for the report column. Empty set
    if the query fails - a missing report is better than a failed run."""
    from caveclient import CAVEclient

    try:
        df = CAVEclient(cloud_path).materialize.query_table(
            "proofreading_status_and_strategy",
            select_columns=["pt_root_id"],
            filter_in_dict={"strategy_axon": list(status)},
        )
        return set(int(i) for i in df["pt_root_id"].tolist())
    except Exception as e:
        print(f"WARNING: could not read the proofreading table ({e}). "
              f"The proofread column will read 'unknown'.")
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cell_type", type=str, default="neuron",
                        help="coarse type: [neuron, astrocyte, microglia, oligo, pericyte, OPC]")
    parser.add_argument("--cell_neuron_type", type=str, default=None,
                        help="specific type, e.g. 23P, 5P-ET. Empty accepts any neuron type.")
    parser.add_argument("--cell_table_name", type=str, default="aibs_metamodel_celltypes_v661")
    parser.add_argument("--cloudpath", type=str,
                        default="precomputed://gs://iarpa_microns/minnie/minnie65/seg_m1300")
    parser.add_argument("--emimesh_dir", type=str, default="emimesh",
                        help="where the pipeline's .cache and config_files live, so the "
                             "tool reads the same cell table the download step will")
    parser.add_argument("--soma_radius_nm", type=float, default=30_000,
                        help="only pairs whose somata are within this are considered")
    parser.add_argument("--max_pairs", type=int, default=200,
                        help="how many of the closest soma pairs to actually rank. This, "
                             "not the radius, bounds the run: the radius alone leaves "
                             "~1.7e8 pairs for 23P.")
    parser.add_argument("--max_distance_nm", type=float, default=2_000,
                        help="report pairs whose skeletons come within this")
    parser.add_argument("--resolve_below_nm", type=float, default=None,
                        help="treat pairs closer than this as equally touching and rank "
                             "them by bounding-box volume instead, cheapest first. Set it "
                             "to the gap the dilate/erode pair actually makes, about "
                             "2 * dx (~400 nm at dx 200) - NOT dx: the measured top 23P "
                             "contacts are 217-293 nm, so 200 would catch none of them "
                             "while 500 catches all. Default: rank by distance alone.")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--write_configs", action="store_true",
                        help="write a runnable config per top pair, ids filled in")
    parser.add_argument("--template", type=str, default="config_files/neuron_pair.yml",
                        help="config to take the meshing settings from, relative to emimesh_dir")
    args = parser.parse_args()

    emimesh_dir = Path(args.emimesh_dir).resolve()
    if not emimesh_dir.is_dir():
        raise SystemExit(f"--emimesh_dir {emimesh_dir} does not exist")

    # cached_cell_table resolves .cache relative to the working directory, and
    # the download step runs inside emimesh/ - read the same cache it will
    cwd = Path.cwd()
    import os
    os.chdir(emimesh_dir)
    try:
        df = cached_cell_table(args.cell_table_name, args.cloudpath)
    finally:
        os.chdir(cwd)

    if args.cell_type == "neuron" and args.cell_neuron_type is not None:
        cell_df = df[df["cell_type"] == args.cell_neuron_type]
    else:
        cell_df = df[df["cell_type_basic"] == args.cell_type]
    label = args.cell_neuron_type or args.cell_type
    if len(cell_df) == 0:
        raise SystemExit(
            f"No cells of type '{label}' in table '{args.cell_table_name}'. "
            f"Known types: {sorted(df['cell_type'].unique())}"
        )
    print(f"{len(cell_df)} cells of type {label}")

    soma_nm = np.array(cell_df["pt_position"].tolist(), dtype=np.float64) * VIEWER_RESOLUTION
    index_pairs = shortlist_soma_pairs(soma_nm, args.soma_radius_nm, args.max_pairs)
    if not index_pairs:
        raise SystemExit(f"No soma pairs within {args.soma_radius_nm * 1e-3:.0f} um.")

    root_ids = cell_df["pt_root_id"].values
    needed = sorted({i for pair in index_pairs for i in pair})
    print(f"{len(index_pairs)} closest soma pairs kept (of those within "
          f"{args.soma_radius_nm * 1e-3:.0f} um), {len(needed)} skeletons to fetch")

    candidates = {}
    for n, i in enumerate(needed, start=1):
        cell_id = int(root_ids[i])
        try:
            vertices = load_skeleton_nm(cell_id, emimesh_dir / ".cache" / "skeletons")
        except Exception as e:  # a cell without a skeleton is not a candidate
            print(f"  [{n}/{len(needed)}] skipping {cell_id}: {e}")
            continue
        candidates[cell_id] = {"vertices": vertices, "soma": soma_nm[i]}
        print(f"  [{n}/{len(needed)}] {cell_id}: {len(vertices)} vertices")

    id_pairs = [(int(root_ids[i]), int(root_ids[j])) for i, j in index_pairs]
    proofread = proofread_root_ids()
    ranked = rank_pairs(candidates, args.max_distance_nm, pairs=id_pairs,
                        proofread_ids=proofread, resolve_below_nm=args.resolve_below_nm)

    print(f"\n{len(ranked)} of {len(id_pairs)} pairs are within "
          f"{args.max_distance_nm * 1e-3:.2f} um, centerline to centerline")
    if args.resolve_below_nm is not None:
        below = sum(1 for r in ranked if r["min_distance"] < args.resolve_below_nm)
        print(f"{below} of them are within {args.resolve_below_nm * 1e-3:.2f} um and so "
              f"rank by box volume, cheapest first")
    print()

    def mark(flag):
        return "?" if proofread is None else ("yes" if flag else "no")

    print(f"{'cell_id A':>20} {'cell_id B':>20} {'min um':>8} {'soma um':>9} "
          f"{'proofread':>11} {'union um^3':>11}  union extent um")
    for r in ranked[: args.top]:
        a, b = r["cell_ids"]
        extent = ", ".join(f"{e * 1e-3:.0f}" for e in r["union_extent_nm"])
        pf = f"{mark(r['proofread'][0])}/{mark(r['proofread'][1])}"
        # nm^3 -> um^3 is 1e-9, and the numbers span orders of magnitude
        print(f"{a:>20} {b:>20} {r['min_distance'] * 1e-3:>8.3f} "
              f"{r['soma_distance'] * 1e-3:>9.2f} {pf:>11} "
              f"{r['union_volume_nm3'] * 1e-9:>11.3g}  {extent}")

    if not ranked:
        return
    if args.write_configs:
        written = write_pair_configs(
            ranked[: args.top], emimesh_dir / "config_files" / "neuron_pair",
            emimesh_dir / args.template, prefix=label,
        )
        print("\nWrote:")
        for p in written:
            print(f"  {p}")
        print(f"\ncd {emimesh_dir} && snakemake --configfile "
              f"{written[0].relative_to(emimesh_dir)} --use-conda --cores 20")
    else:
        print("\nRe-run with --write_configs to get runnable configs with these ids in them.")


if __name__ == "__main__":
    main()
