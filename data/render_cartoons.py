"""
render_cartoons.py

Render sampled synthetic backbones as PyMOL cartoon (default ribbon) figures —
helices as coils/ribbons, strands as arrows, coloured by secondary structure
(PyMOL `dss`). A grid of N structures per split is drawn via PyMOL grid_mode.

This writes temporary PDB files (resname GLY backbone N,CA,C,O) and shells out
to the system PyMOL, so it does not need pymol importable in the current env.

  python data/render_cartoons.py --synth-dir data/synth --out-dir data/synth/viz \
      --n-show 9 --pymol /usr/bin/pymol
"""

import argparse
import json
import os
import subprocess
import tempfile

import numpy as np

ATOMS = ['N', 'CA', 'C', 'O']


def write_pdb(coords, path):
    """coords (L,4,3) [N,CA,C,O] -> minimal PDB (all GLY, chain A)."""
    lines = []
    serial = 1
    for i, res in enumerate(coords):
        for a, atom in enumerate(ATOMS):
            x, y, z = res[a]
            elem = atom[0]
            lines.append(
                f"ATOM  {serial:>5} {atom:<4} GLY A{i + 1:>4}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           {elem:>2}")
            serial += 1
    lines.append("TER")
    lines.append("END")
    with open(path, 'w') as f:
        f.write("\n".join(lines) + "\n")


def render_split(entries, split, out_dir, n_show, pymol_bin):
    n_show = min(n_show, len(entries))
    idx = np.linspace(0, len(entries) - 1, n_show).astype(int)
    tmp = tempfile.mkdtemp(prefix=f"cartoon_{split}_")
    obj_pdbs = []
    for s, i in enumerate(idx):
        e = entries[i]
        coords = np.asarray(e['coords'], dtype=np.float32)
        rr = e['labels'][2]                      # rmsd_ratio
        obj = f"s{s:02d}_rr{rr:.2f}".replace('.', 'p')
        pdb = os.path.join(tmp, f"{obj}.pdb")
        write_pdb(coords, pdb)
        obj_pdbs.append((obj, pdb))

    out_png = os.path.abspath(os.path.join(out_dir, f"cartoon_{split}.png"))
    script = os.path.join(tmp, "render.pml")
    with open(script, 'w') as f:
        f.write("from pymol import cmd, util\n")
        for obj, pdb in obj_pdbs:
            f.write(f"cmd.load(r'{pdb}', '{obj}')\n")
        f.write("cmd.hide('everything')\n")
        f.write("cmd.show('cartoon')\n")
        f.write("cmd.dss()\n")                    # assign secondary structure
        f.write("cmd.color('marine', 'ss L+\"\"')\n")
        f.write("cmd.color('red', 'ss H')\n")
        f.write("cmd.color('yellow', 'ss S')\n")
        f.write("cmd.bg_color('white')\n")
        f.write("cmd.set('grid_mode', 1)\n")
        f.write("cmd.set('cartoon_transparency', 0.0)\n")
        f.write("cmd.set('ray_opaque_background', 1)\n")
        f.write("cmd.orient()\n")
        f.write(f"cmd.ray(1800, 1800)\n")
        f.write(f"cmd.png(r'{out_png}', dpi=150)\n")

    subprocess.run([pymol_bin, "-cq", script], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Saved {out_png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--synth-dir', dest='synth_dir', default='data/synth')
    p.add_argument('--out-dir', dest='out_dir', default='data/synth/viz')
    p.add_argument('--n-show', dest='n_show', type=int, default=9)
    p.add_argument('--pymol', default='/usr/bin/pymol')
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for split in ('train', 'val', 'test'):
        path = os.path.join(args.synth_dir, f"{split}.json")
        if not os.path.isfile(path):
            print(f"skip {split}: {path} not found"); continue
        with open(path) as f:
            entries = json.load(f)
        render_split(entries, split, args.out_dir, args.n_show, args.pymol)


if __name__ == "__main__":
    main()
