#!/usr/bin/env python3
"""
Script to plot volume fraction of extracellular and intracellular space
vs number of cells from simulation results.

Reads meshstatistic.yml files from
results/cells_cube_highres_volfrac/soma/size30000_ncells<NCELLS>_0/meshes/
and plots ECS and ICS volume fraction as a function of NCELLS.
"""

import os
import re
import yaml
import matplotlib.pyplot as plt
import numpy as np

def read_ecs_shares(base_dir, verbal=False):
    """Read ecs_share from every subdirectory of base_dir.

    Returns a list of (folder_number, dirname, ecs_share) tuples, sorted by
    folder number. The folder number is the trailing index of the directory
    name (e.g. 17 for size10000_ncells550_17).
    """
    entries = []

    skipped_ecs0 = 0
    skipped_missing = 0

    print(f"Searching in {base_dir}")
    for dirname in sorted(os.listdir(base_dir)):
        dirpath = os.path.join(base_dir, dirname)
        if not os.path.isdir(dirpath):
            continue

        # Extract the trailing run index from the directory name
        match = re.search(r'_(\d+)$', dirname)
        if not match:
            if verbal:
                print(f"Skipping directory {dirname}: does not match pattern")
            continue
        folder_number = int(match.group(1))

        stats_file = os.path.join(dirpath, 'meshes', 'meshstatistic.yml')
        if not os.path.exists(stats_file):
            if verbal:
                print(f"Warning: {stats_file} not found, skipping")
            continue

        with open(stats_file, 'r') as f:
            stats = yaml.safe_load(f)

        ecs_share = stats.get('ecs_share')
        if ecs_share is None:
            skipped_missing += 1
            if verbal:
                print(f"Warning: ecs_share not found in {stats_file}, skipping")
            continue
        if ecs_share == 0.0:
            if verbal:
                print(f"Warning: ecs_share is 0.0 in {stats_file}, skipping")
            skipped_ecs0 += 1
            continue

        entries.append((folder_number, dirname, ecs_share))
        # print(f"Processed {dirname}: folder={folder_number}, ecs_share={ecs_share:.4f}")

    print(f"Skipped {skipped_ecs0} entries with ecs_share = 0.0")
    print(f"Skipped {skipped_missing} entries with missing ecs_share")

    entries.sort(key=lambda e: e[0])
    return entries


def plot_ecs_distribution(base_dir=None, output_file=None, nbins=20):
    """Plot a histogram and a labelled scatterplot of ecs_share across runs.

    Reads all folders in emimesh/results/cells_cube_highres/branch (unless a
    different base_dir is given), then writes a two-panel figure: a histogram
    of the ECS volume fractions and a scatterplot of ecs_share vs folder
    number with each point annotated by its folder number.
    """
    if base_dir is None:
        base_dir = os.path.join(
            os.path.dirname(__file__),
            '..',
            'emimesh',
            'results',
            'cells_cube_highres',
            'branch'
        )

    entries = read_ecs_shares(base_dir)
    if len(entries) == 0:
        print("Error: No data found. Exiting.")
        return

    folder_numbers = [e[0] for e in entries]
    ecs_shares = [e[2] for e in entries]

    mean = np.mean(ecs_shares)
    std = np.std(ecs_shares, ddof=1) if len(ecs_shares) > 1 else 0.0
    print(f"\nFound {len(entries)} runs with ecs_share.")
    print(f"mean={mean:.4f}, std={std:.4f}, "
          f"min={min(ecs_shares):.4f}, max={max(ecs_shares):.4f}")

    fig, (ax_hist, ax_scatter) = plt.subplots(1, 2, figsize=(14, 6))

    # Histogram
    ax_hist.hist(ecs_shares, bins=nbins, color='steelblue', edgecolor='black', alpha=0.8)
    ax_hist.axvline(mean, color='crimson', linestyle='--',
                    label=f'mean = {mean:.4f}\nstd = {std:.4f}')
    ax_hist.set_xlabel('ECS Volume Fraction')
    ax_hist.set_ylabel('Count')
    ax_hist.set_title(f'Distribution of ECS Volume Fraction (n={len(ecs_shares)})')
    ax_hist.grid(True, linestyle='--', alpha=0.5)
    ax_hist.legend()

    # Scatter with folder-number labels
    ax_scatter.scatter(folder_numbers, ecs_shares, color='steelblue',
                       edgecolor='black', zorder=3)
    ax_scatter.axhline(mean, color='crimson', linestyle='--',
                       label=f'mean = {mean:.4f}')
    # Stagger the labels vertically so dense clusters stay readable
    for i, (folder_number, _, ecs_share) in enumerate(entries):
        offset = (0, 7) if i % 2 == 0 else (0, -13)
        ax_scatter.annotate(str(folder_number), (folder_number, ecs_share),
                            textcoords='offset points', xytext=offset,
                            ha='center', fontsize=7)
    ax_scatter.set_xlabel('Folder Number')
    ax_scatter.set_ylabel('ECS Volume Fraction')
    ax_scatter.set_title('ECS Volume Fraction per Run')
    ax_scatter.grid(True, linestyle='--', alpha=0.5)
    ax_scatter.legend()

    fig.tight_layout()

    if output_file is None:
        output_file = os.path.join(base_dir, 'ecs_distribution.png')
    fig.savefig(output_file, dpi=150)
    plt.close(fig)
    print(f"Plot saved to {output_file}")


def main():
    # Base directory where the results are stored
    base_dir = os.path.join(
        os.path.dirname(__file__),
        '..',
        'emimesh',
        'results',
        'cells_cube_highres_volfrac',
        'branch'
    )

    # List to store data
    ncells_list = []
    ecs_frac_list = []
    ics_frac_list = []

    skipped_ecs0 = 0
    skipped_missing = 0

    print(f"Searching in {base_dir}")
    # Iterate over subdirectories in base_dir
    for dirname in sorted(os.listdir(base_dir)):
        dirpath = os.path.join(base_dir, dirname)
        if not os.path.isdir(dirpath):
            continue

        # Extract number of cells from directory name
        # Pattern: size30000_ncells<number>_0
        match = re.search(r'ncells(\d+)_', dirname)
        if not match:
            print(f"Skipping directory {dirname}: does not match pattern")
            continue
        ncells = int(match.group(1))

        # Path to meshstatistic.yml
        stats_file = os.path.join(dirpath, 'meshes', 'meshstatistic.yml')
        if not os.path.exists(stats_file):
            print(f"Warning: {stats_file} not found, skipping")
            continue

        # Load the YAML file
        with open(stats_file, 'r') as f:
            stats = yaml.safe_load(f)

        # Extract extracellular volume fraction (ecs_share)
        ecs_share = stats.get('ecs_share')
        if ecs_share is None:
            skipped_missing += 1
            print(f"Warning: ecs_share not found in {stats_file}, skipping")
            continue

        if ecs_share == 0.0:
            skipped_ecs0 += 1
            print(f"Warning: ecs_share is 0.0 in {stats_file}, skipping")
            continue

        # Intracellular volume fraction is 1 - ecs_share
        ics_share = 1.0 - ecs_share

        # Store data
        ncells_list.append(ncells)
        ecs_frac_list.append(ecs_share)
        ics_frac_list.append(ics_share)
        # print(f"Processed {dirname}: ncells={ncells}, ecs_share={ecs_share:.4f}, ics_share={ics_share:.4f}")

    # Check if we have any data
    if len(ncells_list) == 0:
        print("Error: No data found. Exiting.")
        return

    print(f"Skipped {skipped_ecs0} entries with ecs_share = 0.0")
    print(f"Skipped {skipped_missing} entries with missing ecs_share")

    # Sort by number of cells (just in case)
    sorted_indices = np.argsort(ncells_list)
    ncells_list = [ncells_list[i] for i in sorted_indices]
    ecs_frac_list = [ecs_frac_list[i] for i in sorted_indices]
    ics_frac_list = [ics_frac_list[i] for i in sorted_indices]

    print(f"\nFound {len(ncells_list)} data points.")
    print("ncells:", ncells_list)
    print("ecs_frac:", ecs_frac_list)
    print("ics_frac:", ics_frac_list)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.plot(ncells_list, ecs_frac_list, 'o-', label='Extracellular (ECS)')
    plt.plot(ncells_list, ics_frac_list, 's-', label='Intracellular (ICS)')
    plt.xlabel('Number of Cells')
    plt.ylabel('Volume Fraction')
    plt.title('Volume Fraction of Extracellular and Intracellular Space vs Number of Cells')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.tight_layout()

    # Save the plot
    # output_dir = os.path.dirname(__file__)
    # output_dir = os.path.dirname(__file__)
    output_file = os.path.join(base_dir, 'volume_fraction_vs_ncells.png')
    plt.savefig(output_file, dpi=150)
    print(f"Plot saved to {output_file}")

    # Optionally show the plot (uncomment if running interactively)
    # plt.show()

if __name__ == '__main__':
    plot_ecs_distribution(base_dir="../emimesh/results/cells_cube_highres/branch")
    plot_ecs_distribution(base_dir="../emimesh/results/cells_cube_highres/soma")