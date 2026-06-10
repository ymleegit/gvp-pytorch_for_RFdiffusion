"""
rfd_features.py

Backbone-analysis scalar features for the RFdiffusion designability scorer.

Ported (and lightly adapted) from a numpy `feature_extraction.py` reference so
that the GVP-GNN can ingest physically-grounded, force-field-free descriptors of
a backbone in addition to the standard dihedral/orientation features:

  1. Ramachandran favourability      (per residue, [0,1])
  2. Geometric stereochemistry       (per residue, 5 local violation detectors)
  3. Kabsch-Sander backbone H-bond   (per residue energy; also a pairwise matrix
                                       used as a per-edge feature)

All functions operate on a coordinate array of shape (L, 4, 3) whose atom axis is
ordered N, CA, C, O -- the same order produced by `data/rfd_n_label_to_json.py`
and `gvp.data.CATHDataset`. Everything is pure numpy (no PyRosetta / DSSP binary).
"""

import numpy as np


# --------------------------------------------------------------------------- IO
def _split(coords):
    """(L,4,3) [N,CA,C,O] -> (N, CA, C, O) each (L,3) float32."""
    coords = np.asarray(coords, dtype=np.float32)
    return coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3]


# ----------------------------------------------------------------- dihedrals
def _dihedral_batch(p0, p1, p2, p3):
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / (np.linalg.norm(b1, axis=1, keepdims=True) + 1e-8)
    v = b0 - (b0 * b1n).sum(-1, keepdims=True) * b1n
    w = b2 - (b2 * b1n).sum(-1, keepdims=True) * b1n
    x = (v * w).sum(-1)
    y = (np.cross(b1n, v) * w).sum(-1)
    return np.arctan2(y, x).astype(np.float32)


def compute_dihedrals(coords):
    """phi, psi, omega (radians). Termini copy their nearest defined neighbour."""
    N, CA, C, _ = _split(coords)
    L = len(CA)
    phi = np.zeros(L, np.float32); psi = np.zeros(L, np.float32); omega = np.zeros(L, np.float32)
    if L > 1:
        phi[1:] = _dihedral_batch(C[:-1], N[1:], CA[1:], C[1:]); phi[0] = phi[1]
        psi[:-1] = _dihedral_batch(N[:-1], CA[:-1], C[:-1], N[1:]); psi[-1] = psi[-2]
        omega[1:] = _dihedral_batch(CA[:-1], C[:-1], N[1:], CA[1:]); omega[0] = omega[1]
    return phi, psi, omega


# ----------------------------------------------------------- Ramachandran
_RAMA_REGIONS = [
    (-63.0, -43.0, 22.0),   # alpha-helix
    (-120.0, 130.0, 28.0),  # beta-sheet
    (57.0,   47.0, 22.0),   # L-alpha
    (-70.0,  140.0, 28.0),  # PPII / extended
    (-60.0,  150.0, 25.0),  # anti-parallel beta
]


def ramachandran_score(phi, psi):
    """Per-residue favourability in [0,1] from a mixture of canonical basins.
    A histogram fit on Top8000 (phi,psi) would be better for production; this
    basin mixture is the cheap fallback."""
    phi_d, psi_d = np.degrees(phi), np.degrees(psi)
    score = np.zeros(len(phi_d), np.float32)
    for c_phi, c_psi, sigma in _RAMA_REGIONS:
        d_phi = ((phi_d - c_phi + 180) % 360) - 180
        d_psi = ((psi_d - c_psi + 180) % 360) - 180
        score += np.exp(-(d_phi ** 2 + d_psi ** 2) / (2 * sigma ** 2))
    return (1.0 - np.exp(-score)).astype(np.float32)


# --------------------------------------------- geometric stereochemistry
def compute_stereochem(coords, omega):
    """(L,5): [ca_bond_dev, omega_dev, angle_dev, clash, contact_number]."""
    N, CA, C, _ = _split(coords)
    L = len(CA)
    ca_bond_dev = np.zeros(L, np.float32)
    if L > 1:
        d = np.linalg.norm(CA[1:] - CA[:-1], axis=1)
        ca_bond_dev[:-1] = np.abs(d - 3.8); ca_bond_dev[-1] = ca_bond_dev[-2]
    omega_dev = np.abs(np.abs(omega) - np.pi).astype(np.float32)
    v1, v2 = N - CA, C - CA
    cos_a = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-8)
    angle_dev = np.abs(np.arccos(np.clip(cos_a, -1, 1)) - 1.939).astype(np.float32)
    dmat = np.linalg.norm(CA[:, None] - CA[None, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    for i in range(L - 1):
        dmat[i, i + 1] = dmat[i + 1, i] = np.inf
    clash = (dmat < 4.0).sum(1).astype(np.float32) / 5.0
    contact = (dmat < 10.0).sum(1).astype(np.float32) / 20.0
    return np.stack([ca_bond_dev, omega_dev, angle_dev, clash, contact], axis=1)


# --------------------------------------- Kabsch-Sander backbone H-bond energy
def compute_hbond_matrix(coords, e_cut=-0.5):
    """Pairwise DSSP electrostatic backbone H-bond energy matrix (L,L), kcal/mol.

    C=O(i) ... H-N(j):  E = 0.084*332*(1/r_ON + 1/r_CH - 1/r_OH - 1/r_CN).
    Entry [i, j] is the donor i (C=O) / acceptor j (N-H) energy. Only favourable
    bonds (E < e_cut) are kept; |i-j| < 2 pairs are zeroed. More negative = a
    better-satisfied H-bond. This is the shared computation behind both the
    per-residue node feature and the per-edge feature."""
    N, CA, C, O = _split(coords)
    L = len(N)
    if L < 3:
        return np.zeros((L, L), np.float32)
    H = np.full((L, 3), np.nan, np.float32)
    cn = N[1:] - C[:-1]; cn /= (np.linalg.norm(cn, axis=1, keepdims=True) + 1e-8)
    can = N[1:] - CA[1:]; can /= (np.linalg.norm(can, axis=1, keepdims=True) + 1e-8)
    nh = cn + can; nh /= (np.linalg.norm(nh, axis=1, keepdims=True) + 1e-8)
    H[1:] = N[1:] + 1.01 * nh
    Q = 0.084 * 332.0

    def dist(a, b):
        return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1) + 1e-8

    r_ON, r_CH, r_OH, r_CN = dist(O, N), dist(C, H), dist(O, H), dist(C, N)
    E = Q * (1.0 / r_ON + 1.0 / r_CH - 1.0 / r_OH - 1.0 / r_CN)
    E = np.nan_to_num(E, nan=0.0)
    E = np.maximum(E, -9.9)
    idx = np.arange(L)
    E[np.abs(idx[:, None] - idx[None, :]) < 2] = 0.0
    fav = np.where(E < e_cut, E, 0.0).astype(np.float32)
    return fav


def compute_hbond_energy(coords, e_cut=-0.5):
    """Per-residue DSSP H-bond energy: sum of favourable energies as both
    donor and acceptor. More negative = better-satisfied H-bond network."""
    L = len(coords)
    if L < 3:
        return np.zeros(L, np.float32)
    fav = compute_hbond_matrix(coords, e_cut=e_cut)
    return (fav.sum(1) + fav.sum(0)).astype(np.float32)


# ----------------------------------------------- combined node feature block
def extra_node_scalars(coords):
    """(L,7) per-residue extra scalar features for the MAIN model:
        [rama(1), stereochem(5), hbond(1)]  appended to the base 6 dihedral
        features -> node_s dim 13.
    """
    phi, psi, omega = compute_dihedrals(coords)
    rama = ramachandran_score(phi, psi)[:, None]          # (L,1)
    stereo = compute_stereochem(coords, omega)            # (L,5)
    hbond = compute_hbond_energy(coords)[:, None]         # (L,1)
    return np.concatenate([rama, stereo, hbond], axis=1).astype(np.float32)
