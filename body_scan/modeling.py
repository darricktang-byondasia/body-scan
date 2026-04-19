import math
import pickle
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import minimize

from .vision import width_profile_from_mask


class SMPLXModel:
    def __init__(self, pkl_path: str, n_betas: int = 10):
        with open(pkl_path, "rb") as f:
            data = pickle.load(f, encoding="latin1")
        self.v_template = np.array(data["v_template"], dtype=np.float64)
        self.faces = np.array(data["f"], dtype=np.int64)
        sd = np.array(data["shapedirs"], dtype=np.float64)
        if sd.ndim == 2:
            sd = sd.reshape(len(self.v_template), 3, -1)
        self.shapedirs = sd[:, :, :n_betas]
        self.n_betas = n_betas

    def forward(self, betas: np.ndarray) -> np.ndarray:
        b = np.asarray(betas, dtype=np.float64)[: self.n_betas]
        return self.v_template + np.einsum("ijk,k->ij", self.shapedirs, b)

    def scale_to_height(self, verts: np.ndarray, height_cm: float) -> np.ndarray:
        ys = verts[:, 1]
        return verts * (height_cm / max(ys.max() - ys.min(), 1e-8))

    def width_profile(self, verts: np.ndarray, view: str, n: int = 60):
        yv = verts[:, 1]
        xv = verts[:, 0] if view == "front" else verts[:, 2]
        y_min, y_max = yv.min(), yv.max()
        bh = (y_max - y_min) / n
        ws = []
        for yt in np.linspace(y_min, y_max, n):
            idx = np.abs(yv - yt) < bh * 0.9
            ws.append(float(xv[idx].max() - xv[idx].min()) if idx.sum() > 1 else 0.0)
        return np.array(ws) / max(y_max - y_min, 1e-8)

    def torso_width_profile(self, verts: np.ndarray, view: str, n: int = 60):
        yv = verts[:, 1]
        xv = verts[:, 0]
        zv = verts[:, 2]
        y_min, y_max = yv.min(), yv.max()
        bh = (y_max - y_min) / n

        hip_frac = y_min + (y_max - y_min) * 0.50
        hip_band = (y_max - y_min) * 0.03
        hip_mask = (yv > hip_frac - hip_band) & (yv < hip_frac + hip_band)
        if hip_mask.sum() > 5:
            torso_x_lim = float(np.abs(xv[hip_mask]).max()) * 1.25
        else:
            torso_x_lim = (y_max - y_min) * 0.12

        torso_mask = np.abs(xv) <= torso_x_lim
        measure_v = xv if view == "front" else zv
        ws = []
        for yt in np.linspace(y_min, y_max, n):
            idx = (np.abs(yv - yt) < bh * 0.9) & torso_mask
            if idx.sum() > 1:
                ws.append(float(measure_v[idx].max() - measure_v[idx].min()))
            else:
                idx_all = np.abs(yv - yt) < bh * 0.9
                ws.append(float(measure_v[idx_all].max() - measure_v[idx_all].min()) if idx_all.sum() > 1 else 0.0)
        return np.array(ws) / max(y_max - y_min, 1e-8)


N_BETAS = 30


def resolve_compute_device(device: str = "auto") -> str:
    requested = (device or "auto").strip().lower()
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        return "cpu"
    has_cuda = bool(torch.cuda.is_available())
    if requested == "cuda":
        return "cuda" if has_cuda else "cpu"
    return "cuda" if has_cuda else "cpu"


def init_betas_from_anthropometry(height_cm: float, weight_kg: float) -> np.ndarray:
    bmi = weight_kg / (height_cm / 100) ** 2
    betas = np.zeros(N_BETAS)
    betas[0] = np.clip((bmi - 22.0) / 5.0, -2.5, 2.5)
    betas[1] = np.clip((height_cm - 172.0) / 18.0, -2.5, 2.5)
    return betas


def region_weights(n: int, view: str) -> np.ndarray:
    w = np.ones(n)
    if view == "front":
        w[int(n * 0.52):int(n * 0.82)] = 0.08
        w[int(n * 0.30):int(n * 0.52)] = 1.6
        w[:int(n * 0.30)] = 1.3
    else:
        w[int(n * 0.62):int(n * 0.82)] = 0.15
        w[int(n * 0.44):int(n * 0.62)] = 2.0
        w[int(n * 0.30):int(n * 0.44)] = 1.6
        w[:int(n * 0.30)] = 1.3
    return w


def fit_smplx(
    models_dir: str,
    front_mask: np.ndarray,
    side_mask: np.ndarray,
    height_cm: float,
    weight_kg: float,
    gender: str = "male",
    device: str = "auto",
) -> dict:
    requested_device = (device or "auto").strip().lower()
    compute_device = resolve_compute_device(requested_device)
    if requested_device == "cuda" and compute_device != "cuda":
        print("  [warn] CUDA requested but unavailable; falling back to CPU.")
    if compute_device == "cuda":
        # Fitting currently uses scipy/numpy, so execution remains CPU-bound.
        print("  [info] CUDA detected; current SMPL-X optimizer path still runs on CPU.")
    resolutions = [30, 60, 100]
    targets = {}
    weights = {}
    for n in resolutions:
        targets[n] = {
            "front": width_profile_from_mask(front_mask, n=n)[0],
            "side": width_profile_from_mask(side_mask, n=n)[0],
        }
        weights[n] = {"front": region_weights(n, "front"), "side": region_weights(n, "side")}

    model_order = []
    if gender in ("male", "female"):
        model_order.append((gender, f"SMPLX_{gender.upper()}.pkl"))
    model_order.append(("neutral", "SMPLX_NEUTRAL.pkl"))

    all_results = {}
    for name, fname in model_order:
        path = Path(models_dir) / "smplx" / fname
        if not path.exists():
            continue
        model = SMPLXModel(str(path), n_betas=N_BETAS)

        def _loss(betas, m, n_lev, reg, use_torso_profile):
            v = m.scale_to_height(m.forward(betas), height_cm)
            if use_torso_profile:
                f_pred = m.torso_width_profile(v, "front", n_lev)
            else:
                f_pred = m.width_profile(v, "front", n_lev)
            s_pred = m.width_profile(v, "side", n_lev)
            ft, st = targets[n_lev]["front"], targets[n_lev]["side"]
            fw, sw = weights[n_lev]["front"], weights[n_lev]["side"]
            f_err = fw * (f_pred - ft) ** 2
            s_err = sw * (s_pred - st) ** 2
            return 0.32 * np.mean(f_err) + 0.63 * np.mean(s_err) + reg * np.sum(betas**2)

        bounds = [(-5.0, 5.0)] * N_BETAS
        inits = [init_betas_from_anthropometry(height_cm, weight_kg), np.zeros(N_BETAS)]
        rng = np.random.RandomState(42)
        for _ in range(6):
            perturbed = inits[0].copy()
            perturbed += rng.randn(N_BETAS) * 0.8
            inits.append(np.clip(perturbed, -4.0, 4.0))
        for _ in range(2):
            perturbed = inits[0].copy()
            perturbed += rng.randn(N_BETAS) * 1.6
            inits.append(np.clip(perturbed, -4.5, 4.5))

        best_for_model = None
        for init in inits:
            res = minimize(
                lambda b: _loss(b, model, 30, 0.005, True),
                init,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 400, "ftol": 1e-10},
            )
            res = minimize(
                lambda b: _loss(b, model, 60, 0.003, True),
                res.x,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 600, "ftol": 1e-11},
            )
            res = minimize(
                lambda b: _loss(b, model, 100, 0.001, True),
                res.x,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 1000, "ftol": 1e-12},
            )
            if best_for_model is None or res.fun < best_for_model.fun:
                best_for_model = res

        print(f"    {name.upper()} loss={best_for_model.fun:.6f}")
        all_results[name] = {"fname": fname, "betas": best_for_model.x, "loss": float(best_for_model.fun)}
        del model  # free memory before next iteration

    if not all_results:
        return None
    gendered = all_results.get(gender)
    neutral = all_results.get("neutral")
    if gendered and neutral:
        chosen_name = "neutral" if neutral["loss"] < gendered["loss"] * 0.70 else gender
    elif gendered:
        chosen_name = gender
    else:
        chosen_name = "neutral"
    chosen = all_results[chosen_name]
    model = SMPLXModel(str(Path(models_dir) / "smplx" / chosen["fname"]), n_betas=N_BETAS)
    return {"name": chosen_name, "model": model, "betas": chosen["betas"], "loss": chosen["loss"]}


def _entity_perimeters(section) -> list:
    perimeters = []
    for entity in section.entities:
        pts = entity.discrete(section.vertices)
        perim = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        if perim > 0:
            perimeters.append(perim)
    return sorted(perimeters, reverse=True)


def _strip_arms(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    verts = mesh.vertices
    y_min, y_max = mesh.bounds[0][1], mesh.bounds[1][1]
    span = y_max - y_min
    hip_y = y_min + span * 0.50
    band = span * 0.03
    hip_mask = (verts[:, 1] > hip_y - band) & (verts[:, 1] < hip_y + band)
    if hip_mask.sum() < 10:
        return mesh
    torso_half_x = float(np.abs(verts[hip_mask, 0]).max()) * 1.25
    torso_half_x = max(torso_half_x, span * 0.10)
    arm_junction_y = y_min + span * 0.62
    is_arm = (np.abs(verts[:, 0]) > torso_half_x) & (verts[:, 1] > arm_junction_y)
    face_has_arm = is_arm[mesh.faces].any(axis=1)
    keep = mesh.faces[~face_has_arm]
    if len(keep) < 100:
        return mesh
    return trimesh.Trimesh(vertices=verts, faces=keep, process=False)


def _section_circ_ellipse(mesh: trimesh.Trimesh, y: float, clothing_offset: float = 0.0) -> float:
    try:
        section = mesh.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
    except Exception:
        return 0.0
    if section is None:
        return 0.0
    pts = section.vertices
    if len(pts) < 3:
        return 0.0
    x_range = float(pts[:, 0].max() - pts[:, 0].min())
    z_range = float(pts[:, 2].max() - pts[:, 2].min())
    a = max(x_range / 2 - clothing_offset, 0.5)
    b = max(z_range / 2 - clothing_offset, 0.5)
    h = ((a - b) ** 2) / ((a + b) ** 2 + 1e-9)
    return math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(max(4 - 3 * h, 0))))


def _scan_range(
    mesh: trimesh.Trimesh,
    frac_lo: float,
    frac_hi: float,
    steps: int,
    mode: str,
    max_plausible: float = 200.0,
    use_ellipse: bool = False,
    clothing_offset: float = 0.0,
) -> tuple:
    y_min, y_max = mesh.bounds[0][1], mesh.bounds[1][1]
    span = y_max - y_min
    best_circ, best_frac = 0.0, (frac_lo + frac_hi) / 2
    for frac in np.linspace(frac_lo, frac_hi, steps):
        y = y_min + span * frac
        c = _section_circ_ellipse(mesh, y, clothing_offset) if use_ellipse else 0.0
        if c <= 0 or c > max_plausible:
            continue
        if mode == "min" and (best_circ == 0 or c < best_circ):
            best_circ, best_frac = c, frac
        elif mode == "max" and c > best_circ:
            best_circ, best_frac = c, frac
    return best_circ, best_frac


def _section_circ_limb_ellipse(mesh: trimesh.Trimesh, y: float, clothing_offset: float = 0.0) -> float:
    try:
        section = mesh.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
    except Exception:
        return 0.0
    if section is None:
        return 0.0
    entities = []
    for entity in section.entities:
        pts = entity.discrete(section.vertices)
        if len(pts) < 3:
            continue
        x_range = float(pts[:, 0].max() - pts[:, 0].min())
        z_range = float(pts[:, 2].max() - pts[:, 2].min())
        a = max(x_range / 2 - clothing_offset, 0.5)
        b = max(z_range / 2 - clothing_offset, 0.5)
        h = ((a - b) ** 2) / ((a + b) ** 2 + 1e-9)
        circ = math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(max(4 - 3 * h, 0))))
        entities.append(circ)
    entities.sort(reverse=True)
    if not entities:
        return 0.0
    if len(entities) >= 2:
        ratio = entities[1] / max(entities[0], 1e-8)
        if ratio > 0.5:
            return float((entities[0] + entities[1]) / 2)
        return float(entities[1])
    return float(entities[0])


def _scan_range_limb(
    mesh: trimesh.Trimesh,
    frac_lo: float,
    frac_hi: float,
    steps: int,
    mode: str,
    max_plausible: float = 100.0,
    clothing_offset: float = 0.0,
) -> tuple:
    y_min, y_max = mesh.bounds[0][1], mesh.bounds[1][1]
    span = y_max - y_min
    best_circ, best_frac = 0.0, (frac_lo + frac_hi) / 2
    for frac in np.linspace(frac_lo, frac_hi, steps):
        y = y_min + span * frac
        c = _section_circ_limb_ellipse(mesh, y, clothing_offset)
        if c <= 0 or c > max_plausible:
            continue
        if mode == "min" and (best_circ == 0 or c < best_circ):
            best_circ, best_frac = c, frac
        elif mode == "max" and c > best_circ:
            best_circ, best_frac = c, frac
    return best_circ, best_frac


def _volume_from_sections(mesh: trimesh.Trimesh, n_slices: int = 80) -> float:
    y_min, y_max = mesh.bounds[0][1], mesh.bounds[1][1]
    span = y_max - y_min
    dy = span / n_slices
    vol = 0.0
    for i in range(n_slices):
        y = y_min + (i + 0.5) * dy
        try:
            section = mesh.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
        except Exception:
            continue
        if section is None:
            continue
        try:
            planar, _ = section.to_2D()
            area = abs(float(planar.area))
        except Exception:
            continue
        vol += area * dy
    return vol


def measure_mesh(mesh: trimesh.Trimesh, height_cm: float, weight_kg: float = 0.0) -> dict:
    bounds_min, bounds_max = mesh.bounds
    y_min, y_max = bounds_min[1], bounds_max[1]
    mesh_h = y_max - y_min
    scale = height_cm / max(mesh_h, 1e-8)
    scaled = mesh.copy()
    scaled.apply_scale(scale)
    y_min_s, y_max_s = scaled.bounds[0][1], scaled.bounds[1][1]
    span = y_max_s - y_min_s
    torso = _strip_arms(scaled)
    m = {}
    cloth = 0.25

    bmi = weight_kg / (height_cm / 100) ** 2 if weight_kg > 0 else 22.0
    plaus_scale = 0.80 if bmi > 28 else 0.70

    chest_c, _ = _scan_range(
        torso,
        0.64,
        0.73,
        40,
        "max",
        max_plausible=height_cm * plaus_scale,
        use_ellipse=True,
        clothing_offset=cloth,
    )
    if chest_c > 0:
        m["chest_circ_cm"] = round(chest_c, 1)
    waist_c, waist_f = _scan_range(
        torso,
        0.56,
        0.65,
        40,
        "min",
        max_plausible=height_cm * plaus_scale,
        use_ellipse=True,
        clothing_offset=cloth,
    )
    if waist_c > 0:
        m["waist_circ_cm"] = round(waist_c, 1)
    hip_c, _ = _scan_range(
        torso,
        0.46,
        0.55,
        40,
        "max",
        max_plausible=height_cm * plaus_scale,
        use_ellipse=True,
        clothing_offset=cloth,
    )
    if hip_c > 0:
        m["hip_circ_cm"] = round(hip_c, 1)
    belly_frac = waist_f - 0.03 if waist_c > 0 else 0.57
    c = _section_circ_ellipse(torso, y_min_s + span * belly_frac, clothing_offset=cloth)
    if c > 0:
        m["belly_circ_cm"] = round(c, 1)
    neck_c, _ = _scan_range(torso, 0.86, 0.92, 25, "min", use_ellipse=True, clothing_offset=0.0)
    if neck_c > 0 and 20 < neck_c < 55:
        m["neck_circ_cm"] = round(neck_c, 1)

    thigh_c, _ = _scan_range_limb(scaled, 0.35, 0.44, 30, "max", clothing_offset=cloth)
    if thigh_c > 0:
        m["thigh_circ_cm"] = round(thigh_c, 1)
    knee_c, _ = _scan_range_limb(scaled, 0.26, 0.32, 15, "min", clothing_offset=cloth)
    if knee_c > 0:
        m["knee_circ_cm"] = round(knee_c, 1)
    calf_c, _ = _scan_range_limb(scaled, 0.16, 0.25, 20, "max", clothing_offset=0.0)
    if calf_c > 0:
        m["calf_circ_cm"] = round(calf_c, 1)
    ankle_c, _ = _scan_range_limb(scaled, 0.04, 0.09, 12, "min", clothing_offset=0.0)
    if ankle_c > 0:
        m["ankle_circ_cm"] = round(ankle_c, 1)

    best_sbr = 0.0
    for frac in np.linspace(0.70, 0.77, 30):
        y_sh = y_min_s + span * frac
        try:
            section = scaled.section(plane_origin=[0, y_sh, 0], plane_normal=[0, 1, 0])
            if section is None:
                continue
            pts = section.vertices
            if len(pts) < 10:
                continue

            x_vals = pts[:, 0]
            z_vals = pts[:, 2]
            x_lo, x_hi = float(x_vals.min()), float(x_vals.max())
            n_bins = 80
            bin_edges = np.linspace(x_lo, x_hi, n_bins + 1)
            z_thick = np.zeros(n_bins)
            for bi in range(n_bins):
                in_bin = (x_vals >= bin_edges[bi]) & (x_vals < bin_edges[bi + 1])
                if in_bin.sum() >= 2:
                    z_thick[bi] = float(z_vals[in_bin].max() - z_vals[in_bin].min())

            max_z = z_thick.max()
            if max_z < 1:
                continue

            threshold = max_z * 0.20
            mid = n_bins // 2

            right_edge = x_hi
            for bi in range(n_bins - 1, mid, -1):
                if z_thick[bi] > threshold:
                    right_edge = float(bin_edges[bi + 1])
                    break

            left_edge = x_lo
            for bi in range(0, mid):
                if z_thick[bi] > threshold:
                    left_edge = float(bin_edges[bi])
                    break

            sbr_cand = right_edge - left_edge
            if 20 < sbr_cand < 70:
                best_sbr = max(best_sbr, sbr_cand)
        except Exception:
            continue
    if best_sbr > 0:
        m["shoulder_breadth_cm"] = round(best_sbr, 1)

    # Upper arm (bicep) from YZ sections along arm direction.
    sbr = m.get("shoulder_breadth_cm", 0)
    if sbr > 0:
        x_max = float(scaled.vertices[:, 0].max())
        half_shoulder = sbr / 2
        arm_length = x_max - half_shoulder
        if arm_length > 10:
            best_bicep = 0.0
            for t in np.linspace(0.20, 0.55, 20):
                x_cut = half_shoulder + arm_length * t
                try:
                    section = scaled.section(plane_origin=[x_cut, 0, 0], plane_normal=[1, 0, 0])
                except Exception:
                    continue
                if section is None:
                    continue
                pts = section.vertices
                if len(pts) < 3:
                    continue
                y_range = float(pts[:, 1].max() - pts[:, 1].min())
                z_range = float(pts[:, 2].max() - pts[:, 2].min())
                a, b = y_range / 2, z_range / 2
                if a < 0.1 or b < 0.1:
                    continue
                h_val = ((a - b) ** 2) / ((a + b) ** 2 + 1e-9)
                circ = math.pi * (a + b) * (1 + 3 * h_val / (10 + math.sqrt(max(4 - 3 * h_val, 0))))
                if circ < 60:
                    best_bicep = max(best_bicep, circ)
            if best_bicep > 0:
                m["upper_arm_circ_cm"] = round(best_bicep, 1)

    mesh_vol_cm3 = abs(float(scaled.volume))
    mesh_vol_l = mesh_vol_cm3 / 1000.0
    if weight_kg > 0:
        expected_min = weight_kg / 1.10
        expected_max = weight_kg / 0.95
        if expected_min <= mesh_vol_l <= expected_max:
            m["volume_l"] = round(mesh_vol_l, 2)
        else:
            integ_l = _volume_from_sections(scaled) / 1000.0
            m["volume_l"] = round(integ_l, 2) if expected_min <= integ_l <= expected_max else round(weight_kg / 1.04, 2)
    else:
        m["volume_l"] = round(mesh_vol_l, 2)
    m["density_kg_l"] = round(0.0, 3)
    return m
