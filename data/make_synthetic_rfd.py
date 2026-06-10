"""
make_synthetic_rfd.py

Mathematical synthetic dataset that mirrors the REAL RFD pipeline's input/label
format, for stress-testing the model where data is NOT the bottleneck.

Matches the cleaned real schema exactly:
  {name, seq, coords (L x 4 x 3, N/CA/C/O), labels(5)}
  labels = [plddt_ratio, plddt_std, rmsd_ratio, rmsd_std, min_rmsd]

Like the real data it has:
  * FAMILIES — `name = synfam{F}_{m}`; members of a family are variants of one
    backbone (shared length + SS composition). Enables family-grouped k-fold,
    the same evaluation used on real data.
  * a simulated per-design ensemble — each backbone gets N "designs" with
    simulated scRMSD and pLDDT values; the 5 labels are computed from that
    ensemble exactly as the real pipeline does, including the LENGTH-DEPENDENT
    rmsd cutoff  cutoff(L) = 1 + 0.5*ln(L).
  * a controllable, learnable signal — ensemble quality is driven by the
    backbone's mean Ramachandran score and Kabsch-Sander H-bond energy (the
    features the *rich* model sees explicitly), plus noise.

  python data/make_synthetic_rfd.py --n-families 200 --out data/synth_v2/all.json
"""

import argparse
import json
import math
import os

import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gvp import rfd_features

# ideal backbone geometry
BL = {'N_CA': 1.458, 'CA_C': 1.525, 'C_N': 1.329, 'C_O': 1.231}
BA = {'N_CA_C': np.radians(111.0), 'CA_C_N': np.radians(116.0),
      'C_N_CA': np.radians(122.0), 'CA_C_O': np.radians(120.8)}

SS_TYPES = {
    'helix': dict(phipsi=(-63.0, -43.0), lo=8,  hi=18, sd=8.0),
    'sheet': dict(phipsi=(-120.0, 130.0), lo=4, hi=8,  sd=10.0),
    'loop':  dict(phipsi=(-90.0, 120.0),  lo=2, hi=6,  sd=40.0),
}


def sample_torsions(rng, L, probs):
    names = list(SS_TYPES.keys())
    phi = np.zeros(L, np.float32); psi = np.zeros(L, np.float32)
    i = 0
    while i < L:
        t = SS_TYPES[rng.choice(names, p=probs)]
        n = min(int(rng.integers(t['lo'], t['hi'] + 1)), L - i)
        cphi, cpsi = t['phipsi']
        phi[i:i + n] = cphi + rng.normal(0, t['sd'], n)
        psi[i:i + n] = cpsi + rng.normal(0, t['sd'], n)
        i += n
    return np.radians(phi).astype(np.float32), np.radians(psi).astype(np.float32)


def _place(a, b, c, length, angle, dihedral):
    bc = c - b; bc /= np.linalg.norm(bc) + 1e-8
    n = np.cross(b - a, bc); n /= np.linalg.norm(n) + 1e-8
    m = np.cross(n, bc)
    d2 = np.array([-length * np.cos(angle),
                   length * np.sin(angle) * np.cos(dihedral),
                   length * np.sin(angle) * np.sin(dihedral)])
    return c + np.stack([bc, m, n], axis=1).dot(d2)


def build_backbone(phi, psi, omega):
    L = len(phi)
    N = np.zeros((L, 3), np.float32); CA = np.zeros((L, 3), np.float32)
    C = np.zeros((L, 3), np.float32); O = np.zeros((L, 3), np.float32)
    N[0] = [0, 0, 0]
    CA[0] = [BL['N_CA'], 0, 0]
    C[0] = CA[0] + BL['CA_C'] * np.array([np.cos(np.pi - BA['N_CA_C']),
                                          np.sin(np.pi - BA['N_CA_C']), 0.0])
    for i in range(L - 1):
        N[i + 1] = _place(N[i], CA[i], C[i], BL['C_N'], BA['CA_C_N'], psi[i])
        CA[i + 1] = _place(CA[i], C[i], N[i + 1], BL['N_CA'], BA['C_N_CA'], omega[i])
        C[i + 1] = _place(C[i], N[i + 1], CA[i + 1], BL['CA_C'], BA['N_CA_C'], phi[i + 1])
    for i in range(L):
        if i < L - 1:
            O[i] = _place(N[i + 1], CA[i], C[i], BL['C_O'], BA['CA_C_O'], np.pi)
        else:
            O[i] = _place(N[i], CA[i], C[i], BL['C_O'], BA['CA_C_O'], 0.0)
    return np.stack([N, CA, C, O], axis=1).astype(np.float32)


def simulate_labels(rng, coords, L, n_designs=300):
    """Simulate an N-design ensemble and reduce to the 5 labels, exactly like the
    real pipeline (length-dependent rmsd cutoff). Quality is driven by the
    backbone's Ramachandran + H-bond features (what the rich model sees).

    n_designs is the analog of the number of MPNN->AF2 designs per backbone:
    small N injects finite-sample (binomial) noise into the ratio/std/min labels;
    large N (e.g. 300) makes them converge to deterministic functions of q
    (low-noise benchmark)."""
    rphi, rpsi, _ = rfd_features.compute_dihedrals(coords)
    mean_rama = float(rfd_features.ramachandran_score(rphi, rpsi).mean())
    mean_hb = float(rfd_features.compute_hbond_energy(coords).mean())
    hb_norm = float(np.tanh(-mean_hb / 2.0))
    q = float(np.clip(0.6 * mean_rama + 0.4 * hb_norm, 0.0, 1.0))   # designability quality

    N = int(n_designs)                             # designs per backbone
    cutoff = 1.0 + 0.5 * math.log(L)               # length-dependent cutoff

    # scRMSD ensemble: lower for high quality; baseline grows with length
    mu_rmsd = (1.0 - q) * 6.0 + 0.5 * math.log(L)
    sig_rmsd = 0.5 + (1.0 - q) * 2.0
    rmsd = np.abs(rng.normal(mu_rmsd, sig_rmsd, N))
    rmsd_ratio = float(np.mean(rmsd <= cutoff))
    rmsd_std = float(rmsd.std())
    min_rmsd = float(rmsd.min())

    # pLDDT ensemble: higher for high quality. Threshold chosen so plddt_ratio
    # spans ~[0,1] across the quality range (avoids a degenerate near-constant label).
    mu_p = 55.0 + 40.0 * q
    sig_p = 3.0 + 7.0 * (1.0 - q)
    plddt = np.clip(rng.normal(mu_p, sig_p, N), 0.0, 100.0)
    plddt_ratio = float(np.mean(plddt >= 80.0))
    plddt_std = float(plddt.std())

    return [plddt_ratio, plddt_std, rmsd_ratio, rmsd_std, min_rmsd]


def make_family(rng, fi, n_members, n_designs=300):
    """A family: shared length + SS composition; members = torsion variants.
    With n_members=1 the structures are fully independent (standard split/CV)."""
    p_helix = float(rng.uniform(0.05, 0.85))
    p_sheet = float(rng.uniform(0.0, 1.0 - p_helix))
    probs = [p_helix, p_sheet, max(1.0 - p_helix - p_sheet, 0.0)]
    L = int(rng.integers(50, 301))
    entries = []
    for mi in range(n_members):
        phi, psi = sample_torsions(rng, L, probs)
        omega = np.radians(180.0 + rng.normal(0, 4.0, size=L)).astype(np.float32)
        coords = build_backbone(phi, psi, omega)
        entries.append({
            'name': f"synfam{fi:04d}_{mi}",
            'seq': 'X' * L,
            'coords': coords.tolist(),
            'labels': simulate_labels(rng, coords, L, n_designs),
        })
    return entries


def main():
    p = argparse.ArgumentParser(description="Synthetic RFD-format dataset (5-label, families)")
    p.add_argument('--n-families', dest='n_families', type=int, default=1000)
    p.add_argument('--min-members', dest='min_members', type=int, default=1)
    p.add_argument('--max-members', dest='max_members', type=int, default=1)
    p.add_argument('--n-designs', dest='n_designs', type=int, default=300,
                   help='designs per backbone in the simulated ensemble (high = low-noise labels)')
    p.add_argument('--out', type=str, default='data/synth_v2/all.json')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    all_entries = []
    for fi in range(args.n_families):
        m = int(rng.integers(args.min_members, args.max_members + 1))
        all_entries.extend(make_family(rng, fi, m, args.n_designs))

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(all_entries, f)

    labs = np.array([e['labels'] for e in all_entries])
    names = ['plddt_ratio', 'plddt_std', 'rmsd_ratio', 'rmsd_std', 'min_rmsd']
    print(f"Wrote {len(all_entries)} structures from {args.n_families} families -> {args.out}")
    for i, n in enumerate(names):
        print(f"  {n:12s} min {labs[:,i].min():.3f}  max {labs[:,i].max():.3f}  "
              f"mean {labs[:,i].mean():.3f}  std {labs[:,i].std():.3f}")


if __name__ == "__main__":
    main()
