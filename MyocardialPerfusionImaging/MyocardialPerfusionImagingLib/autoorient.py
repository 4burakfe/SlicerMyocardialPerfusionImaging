"""Automatic heart ROI and cardiac axes for Processing (numpy only).

Instead of a click on the left ventricle and the three axis lines dragged by hand, Processing starts from
what this file finds (the lines can still be dragged after it):

1. Candidates. The volume is smoothed a little and cut at a few levels of its maximum (the liver or the gut
   may be hotter than the heart, so one level is not enough); every connected part above a level is a
   candidate.
2. Which one is the left ventricle. A candidate is scored by what sets the LV apart from the liver, the gut
   and the stomach: it is hollow (its centroid lies in the cavity, colder than its wall), its wall encloses
   that centroid from most directions (all but the open base), it has the size of a myocardium, and it lies
   on the patient's left of the body. The best one gives the LV center; a low score leaves the click to the
   user, as before.
3. Long axis. Directions within 80 degrees of a typical heart's (left, anterior, inferior) are tried, then
   finer around the best: around the right axis the wall is a ring of even radius and counts at every level,
   and the axis runs through the cold cavity, out of the open base, into the apex (axisCost). The principal
   axes of the hot part are not used: a horseshoe-shaped LV, or its hottest arc, has its longest axis across
   the wall. Each round moves the center to the middle of the wall's rings. The 4 best places are checked
   this way with a wall fit (myocardium.fitWall, as in the Myocardium step) before one is taken.
4. Rotation around the long axis: the anterior wall up (roll 0 in MPIProcessingLogic), as before.

Coordinates: world RAS (mm); arrays are [k, j, i] as slicer.util.arrayFromVolume gives them.
"""

import math

import numpy as np

from MyocardialPerfusionImagingLib import myocardium as wallLib

# ---------------------------------------------------------------------------
# Settings of this file: edit the values here.
# ---------------------------------------------------------------------------
SMOOTHING_MM = 4.0                 # half width of the box filter (two passes) before the candidates are cut
LEVELS = (0.7, 0.55, 0.45, 0.35, 0.25)   # candidate levels, share of the volume's (robust) maximum
PEAK_PERCENTILE = 99.95            # robust maximum: a single hot voxel does not set the levels
BODY_LEVEL = 0.05                  # voxels above this share of the maximum: the body (its centroid)
MYOCARDIUM_ML = (25.0, 450.0)      # plausible volume of the LV wall above a level
LONG_SEMI_AXIS_MM = (18.0, 80.0)   # plausible half length of the LV wall's longest principal axis
ENCLOSURE_REACH_MM = 50.0          # rays from the centroid look for the wall this far ...
ENCLOSURE_START_MM = 4.0           # ... from this far out
ENCLOSURE_DIRECTIONS = 96
MIN_CONFIDENCE = 0.2               # below it the click is left to the user
LEFT_FULL_MM = 30.0                # a part this far left of the body's center counts as left (the LV) ...
LEFT_MIDLINE_MM = 5.0              # ... one at the midline or right of it as a gland, the stomach or the liver
HOLLOW_PROBE_MM = 5.0              # the cavity's counts: mean of the centroid and 6 points this far around it
CHECKED_CANDIDATES = 4             # this many best places (one per place) are checked with a wall fit
SAME_PLACE_MM = 25.0               # candidates of different levels closer than this are the same place
ROUND_LV_RATIO = 1.12              # principal axes this close: the base opening sets the first axis instead
SEARCH_MAX_DEG = 80.0              # long axes tried: this far from the typical axis at most ...
SEARCH_DIRECTIONS = 600            # ... out of this many over the whole sphere, then finer around the best
SEARCH_ROWS_MM = (-25.0, 5.0, 5.0) # rings of rays around a tried axis: from, to, step along it (mm from the center)
SEARCH_ANGLES = 24
SEARCH_REACH_MM = 46.0
POLISH_ROUNDS = 3                  # polishAxis: rounds of the wall fit ...
POLISH_MAX_DEG = 12.0              # ... that may turn the searched axis this far at most ...
POLISH_COST_SLACK = 0.05           # ... while its axisCost rises at most this much
POLISH_BASE_MARGIN_MM = 6.0        # rings this close to the valve plane are not used for the axis


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def priorAxis(azimuthDeg=45.0, elevationDeg=-25.0):
    """Typical LV long axis (base -> apex) in RAS: from the patient's left toward anterior by azimuth,
    toward superior by elevation (negative: inferior), as MPIProcessingLogic.resetAxes."""
    a, e = math.radians(azimuthDeg), math.radians(elevationDeg)
    horizontal = np.array([-math.cos(a), math.sin(a), 0.0])
    return _unit(math.cos(e) * horizontal + math.sin(e) * np.array([0.0, 0.0, 1.0]))


def rollZeroW(u):
    """Anterior direction w of roll 0: superior made perpendicular to the long axis (MPIProcessingLogic.frame)."""
    superior = np.array([0.0, 0.0, 1.0])
    w = superior - np.dot(superior, u) * u
    if np.linalg.norm(w) < 1e-6:
        w = np.array([0.0, 1.0, 0.0]) - np.dot([0.0, 1.0, 0.0], u) * u
    return _unit(w)


# ---------------------------------------------------------------------------
# Volume helpers
# ---------------------------------------------------------------------------
def _boxFilter(array, halfWidths, passes=2):
    out = np.asarray(array, dtype=np.float32)
    for axis, half in enumerate(halfWidths):
        half = int(half)
        if half < 1:
            continue
        for _ in range(passes):
            pad = [(0, 0)] * 3
            pad[axis] = (half + 1, half)
            padded = np.pad(out, pad, mode="edge")
            c = np.cumsum(padded, axis=axis, dtype=np.float64)
            n = out.shape[axis]
            hi = np.take(c, np.arange(2 * half + 1, 2 * half + 1 + n), axis=axis)
            lo = np.take(c, np.arange(0, n), axis=axis)
            out = ((hi - lo) / (2 * half + 1)).astype(np.float32)
    return out


def _trilinear(array, ijk):
    """Samples of a [k, j, i] array at continuous (i, j, k) points; 0 outside."""
    ijk = np.asarray(ijk, dtype=float)
    shape = np.array(array.shape[::-1])
    base = np.floor(ijk).astype(int)
    frac = ijk - base
    values = np.zeros(len(ijk))
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                index = base + np.array([di, dj, dk])
                weight = ((frac[:, 0] if di else 1.0 - frac[:, 0]) * (frac[:, 1] if dj else 1.0 - frac[:, 1])
                          * (frac[:, 2] if dk else 1.0 - frac[:, 2]))
                inside = np.all((index >= 0) & (index < shape), axis=1)
                values[inside] += weight[inside] * array[index[inside, 2], index[inside, 1], index[inside, 0]]
    return values


def labelComponents(mask):
    """6-connected parts of a boolean [k, j, i] mask: (labels, count), labels 1..count, 0 outside."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32), 0
    index = np.arange(1, mask.size + 1, dtype=np.int64).reshape(mask.shape)
    labels = np.where(mask, index, 0)
    big = np.iinfo(np.int64).max
    while True:
        previous = labels
        current = labels
        for axis in range(3):
            for shift in (1, -1):
                neighbour = np.roll(current, shift, axis=axis)
                edge = [slice(None)] * 3
                edge[axis] = 0 if shift == 1 else -1
                neighbour[tuple(edge)] = 0           # no wrap around
                current = np.where(mask & (neighbour > 0), np.minimum(current, np.where(neighbour > 0, neighbour, big)),
                                   current)
        # pointer jumping: every voxel takes the label its label's voxel has (fast convergence)
        flat = current.ravel()
        inside = current > 0
        for _ in range(4):
            jumped = np.where(inside, flat[np.maximum(current, 1) - 1], 0)
            if np.array_equal(jumped, current):
                break
            current = jumped
            flat = current.ravel()
        labels = current
        if np.array_equal(labels, previous):
            break
    unique, inverse = np.unique(labels, return_inverse=True)
    inverse = inverse.reshape(labels.shape).astype(np.int32)
    if unique[0] == 0:
        return inverse, len(unique) - 1
    return inverse + 1, len(unique)


def _fibonacciDirections(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])


# ---------------------------------------------------------------------------
# Finding the LV
# ---------------------------------------------------------------------------
class _Volume:
    def __init__(self, array, ijkToWorld):
        self.array = np.asarray(array, dtype=np.float32)
        self.ijkToWorld = np.asarray(ijkToWorld, dtype=float)
        self.worldToIjk = np.linalg.inv(self.ijkToWorld)
        self.spacing = np.linalg.norm(self.ijkToWorld[:3, :3], axis=0)          # (i, j, k) mm
        self.voxelMl = abs(float(np.linalg.det(self.ijkToWorld[:3, :3]))) / 1000.0
        halfWidths = [max(0, int(round(SMOOTHING_MM / max(s, 1e-3)))) for s in self.spacing[::-1]]   # (k, j, i)
        self.smooth = _boxFilter(self.array, halfWidths)
        positive = self.smooth[self.smooth > 0]
        self.peak = float(np.percentile(positive, PEAK_PERCENTILE)) if positive.size else 0.0

    def world(self, kji):
        kji = np.asarray(kji, dtype=float)
        ijk = kji[:, ::-1]
        return ijk @ self.ijkToWorld[:3, :3].T + self.ijkToWorld[:3, 3]

    def sampleSmooth(self, points):
        ijk = np.asarray(points, dtype=float) @ self.worldToIjk[:3, :3].T + self.worldToIjk[:3, 3]
        return _trilinear(self.smooth, ijk)

    def sample(self, points):
        ijk = np.asarray(points, dtype=float) @ self.worldToIjk[:3, :3].T + self.worldToIjk[:3, 3]
        return _trilinear(self.array, ijk)


_CENTER_PROBE = np.vstack([np.zeros(3), np.eye(3), -np.eye(3)])


def _window(value, low, high, soft):
    """1 inside [low, high], falling off linearly over soft (share of the bound) outside."""
    if value < low:
        return max(0.0, 1.0 - (low - value) / (soft * low))
    if value > high:
        return max(0.0, 1.0 - (value - high) / (soft * high))
    return 1.0


def _leftness(left):
    """0..1 from how far (mm) a part lies to the patient's left of the body's center: the LV clearly left
    (1 from LEFT_FULL_MM), midline glands (salivary, thyroid) and the stomach's midline part about half, the
    liver on the right almost nothing."""
    if left >= LEFT_FULL_MM:
        return 1.0
    if left >= LEFT_MIDLINE_MM:
        return 0.45 + 0.55 * (left - LEFT_MIDLINE_MM) / (LEFT_FULL_MM - LEFT_MIDLINE_MM)
    return max(0.05, 0.45 + 0.4 * (left - LEFT_MIDLINE_MM) / 65.0)


def _candidate(volume, coords, level, bodyCenter, prior, directions):
    """Features and score of one connected part (coords: its [k, j, i] voxel indices)."""
    points = volume.world(coords)
    weights = volume.smooth[coords[:, 0], coords[:, 1], coords[:, 2]].astype(float)
    centroid = np.average(points, axis=0, weights=weights)
    offset = points - centroid
    covariance = (offset * weights[:, None]).T @ offset / weights.sum()
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, eigenvectors = np.maximum(eigenvalues[order], 1e-6), eigenvectors[:, order]
    semiAxes = np.sqrt(5.0 * eigenvalues)
    volumeMl = len(coords) * volume.voxelMl
    threshold = level * volume.peak
    # hollow: the centroid is in the cavity, colder than the wall around it (on the unsmoothed counts: the
    # smoothing would fill a small cavity). Only a bonus: a small heart without attenuation correction can
    # show its cavity filled by the blur.
    wallMean = float(volume.array[coords[:, 0], coords[:, 1], coords[:, 2]].mean())
    atCenter = float(volume.sample(centroid[None] + HOLLOW_PROBE_MM * _CENTER_PROBE).mean())
    hollow = float(np.clip(1.0 - atCenter / max(wallMean, 1e-6), 0.0, 1.0))
    # enclosure: rays from the centroid that cross the part's wall (above the level) and leave it again within
    # the reach of a heart (a compact, closed part; the open base lets some rays through)
    t = np.arange(ENCLOSURE_START_MM, ENCLOSURE_REACH_MM + 1e-6, 2.0)
    rays = centroid[None, None, :] + t[None, :, None] * directions[:, None, :]
    profiles = volume.sampleSmooth(rays.reshape(-1, 3)).reshape(len(directions), len(t))
    hit = (profiles.max(axis=1) >= threshold) & (profiles[:, -1] < threshold)
    enclosure = float(hit.mean())
    openDirections = directions[~hit]
    opening = _unit(openDirections.mean(axis=0)) if len(openDirections) else np.zeros(3)
    size = _window(volumeMl, *MYOCARDIUM_ML, 0.6) * _window(float(semiAxes[0]), *LONG_SEMI_AXIS_MM, 0.5)
    left = float(np.dot(centroid - bodyCenter, [-1.0, 0.0, 0.0]))          # mm to the patient's left of the body
    position = _leftness(left)
    # the open end (base) of an LV faces back toward the right, posterior and superior: against the prior axis
    if len(openDirections) and 0.05 < 1.0 - enclosure < 0.6:
        facing = float(np.dot(opening, -prior))
        orientation = float(np.clip(0.6 + 0.5 * facing, 0.2, 1.0))
    else:
        orientation = 0.6
    score = ((0.55 + 0.45 * min(1.0, hollow / 0.3)) * min(1.0, max(0.0, enclosure - 0.2) / 0.5) * size * position
             * orientation)
    return {"level": level, "centroid": centroid, "axes": eigenvectors.T, "semiAxes": semiAxes,
            "volumeMl": volumeMl, "hollow": hollow, "enclosure": enclosure, "opening": opening,
            "left": left, "score": float(score), "voxels": len(coords)}


def candidates(volume, prior):
    """Scored candidates over all levels, best first."""
    if volume.peak <= 0:
        return []
    body = np.argwhere(volume.smooth > BODY_LEVEL * volume.peak)
    bodyCenter = volume.world(body).mean(axis=0) if len(body) else np.zeros(3)
    directions = _fibonacciDirections(ENCLOSURE_DIRECTIONS)
    minimumVoxels = max(8, int(0.5 * MYOCARDIUM_ML[0] / max(volume.voxelMl, 1e-6)))
    found = []
    for level in LEVELS:
        mask = volume.smooth >= level * volume.peak
        labels, count = labelComponents(mask)
        if not count:
            continue
        sizes = np.bincount(labels.ravel())
        for label in np.nonzero(sizes >= minimumVoxels)[0]:
            if label == 0:
                continue
            coords = np.argwhere(labels == label)
            if len(coords) * volume.voxelMl > 3.0 * MYOCARDIUM_ML[1]:
                continue   # the whole body or the liver with everything around it
            found.append(_candidate(volume, coords, level, bodyCenter, prior, directions))
    found.sort(key=lambda c: c["score"], reverse=True)
    return found


def firstAxis(candidate, prior):
    """Long axis (base -> apex) of a candidate before the wall fit."""
    axes, semi = candidate["axes"], candidate["semiAxes"]
    longest = _unit(axes[0])
    if np.dot(longest, prior) < 0:
        longest = -longest
    opening = candidate["opening"]
    round_ = semi[0] < ROUND_LV_RATIO * semi[1]
    if np.linalg.norm(opening) > 0.5 and (round_ or abs(np.dot(longest, prior)) < 0.3):
        fromOpening = _unit(-opening)
        if np.dot(fromOpening, prior) > 0:
            return fromOpening
    return longest


def _ringRays(volume, center, u, rows):
    """Profiles on rays perpendicular to u (rings at rows mm along it): (profiles [Z, A, T], t, directions [A, 3])."""
    w = rollZeroW(u)
    s = np.cross(u, w)
    theta = np.arange(SEARCH_ANGLES) * (2.0 * math.pi / SEARCH_ANGLES)
    n = np.cos(theta)[:, None] * w + np.sin(theta)[:, None] * s
    t = np.arange(0.0, SEARCH_REACH_MM, 2.0)
    points = (center + rows[:, None, None, None] * u + t[None, None, :, None] * n[None, :, None, :])
    profiles = volume.sample(points.reshape(-1, 3)).reshape(len(rows), SEARCH_ANGLES, len(t))
    return profiles, t, n


def axisCost(volume, center, u):
    """How badly u fits as the LV long axis through center (lower is better). Around the right axis the wall
    is a ring: at one distance and similar counts all around every ring (cv, pv); the axis itself runs through
    the cold cavity and out of the open base (axisCounts) and meets the wall at the apex (apexCounts). An axis
    that cuts across the wall (through the septum and the lateral wall) fails all of these."""
    rows = np.arange(SEARCH_ROWS_MM[0], SEARCH_ROWS_MM[1] + 1e-6, SEARCH_ROWS_MM[2])
    profiles, t, _ = _ringRays(volume, center, u, rows)
    peakIndex = profiles[:, :, 2:].argmax(axis=2) + 2
    radius = t[peakIndex]
    peak = np.take_along_axis(profiles, peakIndex[..., None], 2)[..., 0]
    wall = float(np.median(peak))
    if wall <= 0:
        return 9.0
    cv = float(np.mean(np.std(radius, axis=1) / np.maximum(np.mean(radius, axis=1), 1.0)))
    pv = float(np.mean(np.std(peak, axis=1))) / wall
    axisCounts = float(np.mean(volume.sample(center + np.arange(-35.0, 6.0, 2.0)[:, None] * u))) / wall
    apexCounts = float(np.max(volume.sample(center + np.arange(10.0, 60.0, 2.0)[:, None] * u))) / wall
    return cv + 0.3 * pv + 0.6 * axisCounts + 0.4 * max(0.0, 0.8 - apexCounts)


def ringCenter(volume, center, u):
    """center moved across u to the middle of the wall's rings (its position along u kept)."""
    rows = np.arange(-20.0, 1.0, 5.0)
    profiles, t, n = _ringRays(volume, center, u, rows)
    radius = t[profiles[:, :, 2:].argmax(axis=2) + 2]
    middle = (center + np.mean(radius[..., None] * n[None], axis=1)).mean(axis=0)   # rows' centers, averaged
    offset = middle - center
    return center + offset - np.dot(offset, u) * u


def searchAxis(volume, center, prior, rounds=3):
    """(cost, axis, center): the long axis with the lowest axisCost among directions within SEARCH_MAX_DEG of
    the typical axis, then finer and finer around the best one, the center moved to its rings each round."""
    directions = _fibonacciDirections(SEARCH_DIRECTIONS)
    directions = directions[directions @ prior > math.cos(math.radians(SEARCH_MAX_DEG))]
    center = np.asarray(center, dtype=float)
    best = None
    spread = 0.3
    for _ in range(rounds):
        cost, u = min(((axisCost(volume, center, d), d) for d in directions), key=lambda e: e[0])
        if best is None or cost <= best[0]:
            best = (cost, _unit(u), ringCenter(volume, center, u))
        cost, u, center = best
        w = rollZeroW(u)
        s = np.cross(u, w)
        steps = np.linspace(-spread, spread, 9)
        directions = np.array([_unit(u + a * w + b * s) for a in steps for b in steps])
        spread *= 0.4
    return best


def wallQuality(result):
    """0..1: how much a wall fit looks like an LV wall: a clear wall over the blood pool, at a plausible
    distance from the axis, over a real length below the LV center."""
    grid = result["grid"]
    peak = np.asarray(result["peak"], dtype=float)
    wall = float(np.median(peak))
    cavity = float(result.get("cavityLevel", 0.0))
    contrast = (wall - cavity) / wall if wall > 0 else 0.0
    rows = [r for r in range(grid.nCyl) if grid.z[r] >= float(result.get("baseZ", grid.z[0]))]
    mid = float(np.median(np.asarray(result["mid"])[rows])) if rows else 0.0
    length = -float(result.get("baseZ", 0.0))
    return (float(np.clip(contrast / 0.2, 0.15, 1.0)) * _window(mid, 12.0, 40.0, 0.5)
            * _window(length, 10.0, 80.0, 0.6))


def _checkedBest(volume, found, prior, radius, params):
    """(candidate, confidence): the best places by score, each checked with a wall fit around its first axis."""
    places = []    # [best candidate of a place, [all candidates there]]
    for candidate in found:
        if candidate["score"] <= 0:
            break
        place = next((p for p in places if np.linalg.norm(candidate["centroid"] - p[0]["centroid"]) <= SAME_PLACE_MM),
                     None)
        if place is None:
            if len(places) < CHECKED_CANDIDATES:
                places.append([candidate, [candidate]])
        else:
            place[1].append(candidate)
    if not places:
        return found[0], found[0]["score"]
    checked = []
    for best, members in places:
        # the axis from the largest part there that still scores well: the whole wall rather than its hottest arc
        candidate = max((m for m in members if m["score"] >= 0.6 * best["score"]), key=lambda m: m["volumeMl"])
        candidate["placeScore"] = best["score"]
        try:
            cost, u, center = searchAxis(volume, candidate["centroid"], prior, rounds=1)
            candidate["searched"] = (u, center)
            quality = wallQuality(wallLib.fitWall(volume.sample, center, u, rollZeroW(u), radius, params))
        except Exception:
            quality = 0.0
        candidate["wallQuality"] = quality
        checked.append((best["score"] * quality, candidate))
    checked.sort(key=lambda entry: entry[0], reverse=True)
    return checked[0][1], checked[0][0]


def axisFromWall(result):
    """(center, base -> apex axis) through the centers of the wall's rings (cylinder rows from the valve plane
    to the LV center, then the apical cap) and the apex of a fitWall result; None when too few rings are wall."""
    grid = result["grid"]
    points = grid.points(np.asarray(result["mid"], dtype=float))      # [rows, angles, 3]
    baseZ = float(result.get("baseZ", grid.z[0]))
    rows = [r for r in range(grid.nCyl) if grid.z[r] >= baseZ + POLISH_BASE_MARGIN_MM]
    if len(rows) < 4:
        return None
    centers = [points[r].mean(axis=0) for r in rows] + [points[r].mean(axis=0) for r in range(grid.nCyl, grid.nRows - 1)]
    line = np.array(centers + [points[-1].mean(axis=0)])
    middle = line.mean(axis=0)
    _, _, vt = np.linalg.svd(line - middle)
    u = _unit(vt[0]) * (1.0 if np.dot(vt[0], grid.u) >= 0 else -1.0)
    return middle + np.dot(grid.center - middle, u) * u, u


def polishAxis(volume, center, u, cost, radius, params):
    """The searched axis polished with the fitted wall (axisFromWall), kept only while it stays close to the
    searched one and its axisCost hardly rises (the fit removes the bias of the coarse rings: an uneven wall)."""
    searched = u
    for _ in range(POLISH_ROUNDS):
        try:
            line = axisFromWall(wallLib.fitWall(volume.sample, center, u, rollZeroW(u), radius, params))
        except Exception:
            line = None
        if line is None:
            break
        newCenter, newU = line
        if math.degrees(math.acos(float(np.clip(np.dot(newU, searched), -1.0, 1.0)))) > POLISH_MAX_DEG:
            break
        if axisCost(volume, newCenter, newU) > cost + POLISH_COST_SLACK:
            break
        center, u = newCenter, newU
    return center, u


def findLeftVentricle(array, ijkToWorld, radius=55.0, prior=None, params=None, refine=True):
    """Heart ROI and long axis of a perfusion study.

    array: [k, j, i] counts; ijkToWorld: 4 x 4 (IJK -> world RAS); radius: ROI radius (mm) of the wall fit;
    prior: typical long axis (priorAxis()); params: fitWall parameters (e.g. "resolution").
    Returns {"center", "u" (base -> apex), "w" (anterior, roll 0), "confidence" (0..1), "message",
    "candidate"} or None when nothing like an LV was found."""
    prior = priorAxis() if prior is None else _unit(prior)
    volume = _Volume(array, ijkToWorld)
    found = candidates(volume, prior)
    if not found:
        return None
    fitParams = dict(params or {})
    best, confidence = _checkedBest(volume, found, prior, radius, fitParams)
    center = np.asarray(best.get("searched", (None, best["centroid"]))[1], dtype=float)
    message = (f"LV found at {best['level'] * 100:.0f} % of the maximum: wall {best['volumeMl']:.0f} ml, "
               f"hollow {best['hollow']:.2f}, enclosed {best['enclosure'] * 100:.0f} %")
    if refine:
        cost, u, center = searchAxis(volume, center, prior)
        center, u = polishAxis(volume, center, u, cost, radius, fitParams)
        message += f"; axis searched (cost {cost:.2f}) and polished on the fitted wall"
    else:
        u = best.get("searched", (firstAxis(best, prior),))[0]
    if np.dot(u, prior) < math.cos(math.radians(80.0)):
        confidence *= 0.5
        message += "; unusual axis direction"
    reach = None   # farthest epicardium from the center (mm): the ROI must take it in
    try:
        reach = wallLib.wallReach(wallLib.fitWall(volume.sample, center, u, rollZeroW(u), radius, fitParams), center)
        message += f"; wall reaches {reach:.0f} mm from the center"
    except Exception:
        pass
    return {"center": center, "u": _unit(u), "w": rollZeroW(_unit(u)), "confidence": float(confidence),
            "message": message, "candidate": best, "confident": confidence >= MIN_CONFIDENCE,
            "candidates": found[:6], "reach": reach}


def describeCandidates(found, count=6):
    """One line per candidate (best first), for the log: why the LV was or was not taken."""
    lines = []
    for c in (found or [])[:count]:
        x, y, z = c["centroid"]
        lines.append(f"  score {c['score']:.2f}  level {c['level'] * 100:.0f} %  {c['volumeMl']:.0f} ml  "
                     f"long half axis {c['semiAxes'][0]:.0f} mm  hollow {c['hollow']:.2f}  "
                     f"enclosed {c['enclosure'] * 100:.0f} %  left of body {c['left']:.0f} mm  "
                     + (f"wall fit {c['wallQuality']:.2f}  " if "wallQuality" in c else "") + 
                     f"at R {x:.0f} A {y:.0f} S {z:.0f}")
    return "\n".join(lines)
