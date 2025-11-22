#!/usr/bin/env python3
"""
reconstruct_hits.py
Reads hits.root with two ntuples (Hits, MC). Simulates reconstructed hits
around MC truth (position resolution + multiplicity), maps to a 1cm grid,
fits lines to upper (planeID==0) and lower (planeID==1) triplets,
computes PoCA and projects to central z-plane.

Requires: uproot, pandas, numpy, scipy, tqdm
"""

import uproot
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from tqdm import tqdm
from numpy.linalg import svd, norm

# ----------------- CONFIG -----------------
FILENAME = "hits.root"
HITS_TREE = "Hits"    # change if different
MC_TREE   = "MC"      # change if different

# detector geometry (in mm)
DETECTOR_SIZE_CM = 140.0
DET_SIZE_MM = DETECTOR_SIZE_CM * 10.0    # 140 cm -> 1400 mm
CELL_SIZE_CM = 1.0
CELL_SIZE_MM = CELL_SIZE_CM * 10.0       # 1 cm -> 10 mm

# reconstruction model parameters
R_MEAN_MM = 30.0      # 3.0 cm -> mean radius in mm
R_SIGMA_MM = 2.0      # 0.2 cm -> jitter on radius
POS_SIGMA_MM = 2.0    # position resolution (sigma) in mm
MEAN_MULTIPLICITY = 2.0  # mean number of reconstructed hits per true hit (>=1)

# central plane z to project onto (in mm); choose center of detector z range or z=0
CENTRAL_Z = 0.0

# output file
OUT_RECO_HITS = "reco_hits.parquet"   # or .csv
OUT_SUMMARY = "events_summary.csv"

# ------------------------------------------

def sample_points_around(xy0, n, r_mean_mm=R_MEAN_MM, r_sigma_mm=R_SIGMA_MM, pos_sigma_mm=POS_SIGMA_MM):
    """Sample n reconstructed hit positions around true position xy0=(x,y) in mm.
       Returns array shape (n,2) in mm."""
    thetas = np.random.rand(n) * 2*np.pi
    radii = np.random.normal(loc=r_mean_mm, scale=r_sigma_mm, size=n)
    radii = np.clip(radii, 0.0, None)  # no negative radii

    dx = radii * np.cos(thetas) + np.random.normal(scale=pos_sigma_mm, size=n)
    dy = radii * np.sin(thetas) + np.random.normal(scale=pos_sigma_mm, size=n)
    xs = xy0[0] + dx
    ys = xy0[1] + dy
    return np.vstack([xs, ys]).T

def map_to_cell(x_mm, y_mm, det_size_mm=DET_SIZE_MM, cell_mm=CELL_SIZE_MM):
    """Map x,y in mm to 0-based cell indices (ix,iy).
       origin assumed at center of detector (0,0)."""
    half = det_size_mm / 2.0
    # convert to positive coordinates with (0,0) at bottom-left of detector grid
    xp = x_mm + half
    yp = y_mm + half
    ix = np.floor(xp / cell_mm).astype(int)
    iy = np.floor(yp / cell_mm).astype(int)
    # clip to detector bounds
    nx = int(np.ceil(det_size_mm / cell_mm))
    ix = np.clip(ix, 0, nx-1)
    iy = np.clip(iy, 0, nx-1)
    return ix, iy

def fit_line_svd(points):
    """Fit best 3D line through points (Nx3) using SVD.
       Returns (point_on_line (centroid), direction unit vector)"""
    if len(points) < 2:
        return None, None
    centroid = points.mean(axis=0)
    u, s, vh = svd(points - centroid)
    direction = vh[0]
    # ensure direction is unit length
    direction = direction / np.linalg.norm(direction)
    return centroid, direction

def closest_approach_between_lines(P1, u, P2, v):
    """
    Compute shortest segment between two lines: L1 = P1 + t*u, L2 = P2 + s*v
    Returns (point_on_L1, point_on_L2, distance)
    If parallel, returns midpoint between closest points along perpendicular.
    """
    u = u / norm(u)
    v = v / norm(v)
    w0 = P1 - P2
    a = np.dot(u,u)
    b = np.dot(u,v)
    c = np.dot(v,v)
    d = np.dot(u,w0)
    e = np.dot(v,w0)
    denom = a*c - b*b
    if abs(denom) < 1e-12:
        # parallel (or nearly): choose projection of (P2-P1) onto u
        t = -d / a
        s = 0.0
    else:
        t = (b*e - c*d) / denom
        s = (a*e - b*d) / denom
    pt1 = P1 + t*u
    pt2 = P2 + s*v
    dist = np.linalg.norm(pt1 - pt2)
    return pt1, pt2, dist

# ---------------- Main processing ----------------
def process_file(filename=FILENAME):
    f = uproot.open(filename)
    if HITS_TREE not in f or MC_TREE not in f:
        raise RuntimeError(f"Expecting trees {HITS_TREE} and {MC_TREE} in {filename}")

    hits_tree = f[HITS_TREE]
    mc_tree   = f[MC_TREE]

    # which fields exist? try to read required ones with fallback names
    # assume hits have eventID, planeID, detID, x, y, z, time
    hits_df = hits_tree.arrays(["eventID","planeID","detID","x","y","z","time"], library="pd")
    # mc tree: eventID, x_mc, y_mc, z_mc, px, py, pz, KE
    mc_df = mc_tree.arrays(["eventID","x_mc","y_mc","z_mc","px","py","pz","KE"], library="pd")

    # group by event for iterative processing
    hits_grouped = hits_df.groupby("eventID")
    mc_grouped = mc_df.groupby("eventID")

    # Prepare output collectors
    reco_rows = []
    summary_rows = []

    event_ids = sorted(set(hits_df["eventID"].unique()).intersection(mc_df["eventID"].unique()))
    print(f"Processing {len(event_ids)} events")

    for eid in tqdm(event_ids):
        hdf = hits_grouped.get_group(eid)
        mdf = mc_grouped.get_group(eid)

        # For simplicity assume one MC "true hit" per detector plane (or use first row)
        # If your MC has one primary per event, you may instead use that particle's intersection
        # We'll loop over mc rows and create reco hits around each MC position
        reco_hits_event = []
        for _, mcrow in mdf.iterrows():
            true_x = mcrow["x_mc"]   # mm
            true_y = mcrow["y_mc"]
            true_z = mcrow["z_mc"]
            # multiplicity sample (ensure at least 1)
            n = np.random.poisson(MEAN_MULTIPLICITY)
            if n < 1: n = 1
            pts2d = sample_points_around((true_x, true_y), n,
                                        r_mean_mm=R_MEAN_MM,
                                        r_sigma_mm=R_SIGMA_MM,
                                        pos_sigma_mm=POS_SIGMA_MM)
            for (rx, ry) in pts2d:
                # z: you can smear or use MC z
                rz = true_z + np.random.normal(scale=POS_SIGMA_MM)
                # map to grid cells
                ix, iy = map_to_cell(np.array([rx]), np.array([ry]))
                # append reco row (flatten arrays)
                reco_rows.append({
                    "eventID": int(eid),
                    "rx_mm": float(rx),
                    "ry_mm": float(ry),
                    "rz_mm": float(rz),
                    "cell_ix": int(ix[0]),
                    "cell_iy": int(iy[0]),
                    "mc_x_mm": float(true_x),
                    "mc_y_mm": float(true_y),
                    "mc_z_mm": float(true_z),
                })
                reco_hits_event.append((rx, ry, rz))

        # Now grouping reco hits into upper/lower by using hits' planeID from original hits
        # Simpler approach: find reco hits that fall near the detector plane z locations in hdf
        # But if you have planeIDs per hit, prefer to attach planeID information earlier.
        # Here I'll approximate: group by plane using the unique plane z positions in the hits df
        # Get unique plane z positions from hits (like 6 values)
        unique_plane_z = np.unique(hdf["z"].values)
        # assign reco hit to the nearest plane z
        reco_points = np.array(reco_hits_event) if len(reco_hits_event)>0 else np.empty((0,3))
        plane_groups = {}  # z -> list of points
        if reco_points.shape[0] > 0:
            for pt in reco_points:
                dz = np.abs(unique_plane_z - pt[2])
                iz = np.argmin(dz)
                zplane = unique_plane_z[iz]
                plane_groups.setdefault(zplane, []).append(pt)

        # now find upper and lower groups: convention planeID==0 (upper) and 1 (lower)
        # We'll define upper planes as those with z < 0 (example) — adapt to your geometry
        upper_pts = []
        lower_pts = []
        for zplane, pts in plane_groups.items():
            if zplane < CENTRAL_Z:
                upper_pts.extend(pts)
            else:
                lower_pts.extend(pts)

        # Skip events that don't have 3 points in each side
        if len(upper_pts) < 3 or len(lower_pts) < 3:
            summary_rows.append({"eventID": eid, "accepted": False})
            continue

        # For simplicity take first 3 points on each side (or you could choose best cluster)
        upper3 = np.array(upper_pts[:3])
        lower3 = np.array(lower_pts[:3])

        # Fit lines (3D)
        center_u, dir_u = fit_line_svd(upper3)
        center_l, dir_l = fit_line_svd(lower3)
        if dir_u is None or dir_l is None:
            summary_rows.append({"eventID": eid, "accepted": False})
            continue

        # PoCA
        p1, p2, d = closest_approach_between_lines(center_u, dir_u, center_l, dir_l)
        mid = 0.5*(p1 + p2)
        # project midpoint to central z-plane: find intersection with z=CENTRAL_Z along line connecting p1,p2
        # simpler: use midpoint's x,y as projection (they asked to project 3D points into central XY plane)
        proj_x, proj_y = mid[0], mid[1]

        summary_rows.append({
            "eventID": int(eid),
            "accepted": True,
            "poca_distance_mm": float(d),
            "proj_x_mm": float(proj_x),
            "proj_y_mm": float(proj_y),
            "center_u_x": float(center_u[0]),
            "center_u_y": float(center_u[1]),
            "center_u_z": float(center_u[2]),
            "center_l_x": float(center_l[0]),
            "center_l_y": float(center_l[1]),
            "center_l_z": float(center_l[2])
        })

    # Save outputs
    if len(reco_rows) > 0:
        reco_df = pd.DataFrame(reco_rows)
        reco_df.to_parquet(OUT_RECO_HITS, index=False)
    pd.DataFrame(summary_rows).to_csv(OUT_SUMMARY, index=False)
    print("Done. Saved reco hits and summary.")

if __name__ == "__main__":
    process_file()
