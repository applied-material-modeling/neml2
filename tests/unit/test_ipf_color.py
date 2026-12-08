# Copyright 2024, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: NEML2 -- the New Engineering material Model Library, version 2
# By: Argonne National Laboratory
# OPEN SOURCE LICENSE (MIT)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Tests for the IPF fundamental-sector reduction and the IPF color keys."""

import math
import warnings

import pytest
import torch

import neml2.texture as tex
from neml2.ops import symmetry
from neml2.texture.ipf import laue_operators
from neml2.types import MRP, R2, Vec, euler_rodrigues

torch.manual_seed(0)

ORBIFOLDS = ("432", "23", "622", "6", "32", "3", "42", "4", "222", "2", "1")
CONTINUOUS = ("432", "622", "42", "222")
KEYS = tuple(tex.ipf_color_keys)

# Golden values pinned from external references; see the PR description for how
# they were produced.
EDAX_GOLDEN = [
    ("432", (2.30117, 0.15523, 3.87197), (255, 30, 110), (253, 17, 84)),
    ("432", (2.10069, 0.67431, 4.88702), (121, 255, 136), (147, 240, 157)),
    ("432", (2.29480, 0.56048, 3.86560), (215, 74, 255), (228, 65, 248)),
    ("23", (0.14658, 0.65420, 5.98771), (137, 122, 255), (42, 99, 76)),
    ("23", (5.25450, 1.12176, 1.19644), (248, 214, 255), (112, 31, 129)),
    ("23", (5.47581, 0.49663, 6.06145), (214, 103, 255), (109, 111, 37)),
    ("222", (2.25939, 0.27170, 3.83018), (255, 77, 87), (245, 94, 107)),
    ("222", (2.44748, 1.15806, 5.23381), (186, 255, 179), (191, 234, 202)),
    ("222", (2.80200, 0.98960, 3.24405), (202, 67, 255), (212, 52, 250)),
    ("622", (4.66360, 1.12222, 1.78390), (209, 255, 211), (224, 231, 216)),
    ("622", (2.09999, 0.47977, 4.65595), (255, 159, 55), (251, 139, 40)),
    ("622", (3.99124, 0.18111, 2.42044), (255, 72, 56), (250, 62, 49)),
    ("6", (2.26740, 0.78839, 3.83820), (255, 104, 233), (108, 76, 38)),
    ("6", (4.40018, 0.78735, 1.70064), (255, 90, 239), (132, 97, 30)),
    ("6", (5.18380, 1.97660, 1.39256), (165, 255, 115), (214, 233, 200)),
    ("32", (1.58489, 0.99551, 3.70926), (255, 226, 246), (192, 195, 12)),
    ("32", (1.37339, 1.21238, 4.21973), (140, 44, 255), (137, 10, 207)),
    ("32", (1.00462, 1.35890, 5.06269), (110, 255, 113), (147, 201, 239)),
    ("3", (1.28592, 1.73077, 4.68940), (86, 255, 26), (80, 253, 19)),
    ("3", (2.80200, 0.98960, 3.24405), (218, 255, 127), (232, 231, 210)),
    ("3", (5.38232, 0.99095, 0.66993), (255, 251, 218), (228, 99, 245)),
    ("4", (4.81485, 0.98960, 1.23120), (220, 255, 133), (231, 225, 215)),
    ("4", (3.83018, 0.27170, 2.25939), (255, 77, 87), (228, 5, 44)),
    ("4", (5.32774, 1.72992, 1.26968), (95, 255, 124), (113, 243, 224)),
    ("42", (0.87419, 0.78839, 5.58658), (255, 86, 241), (248, 68, 202)),
    ("42", (1.00462, 1.35890, 5.06269), (135, 255, 228), (143, 240, 232)),
    ("42", (5.11131, 0.23842, 0.39892), (255, 75, 76), (247, 81, 81)),
    ("2", (5.04859, 1.52314, 2.20225), (50, 255, 127), (30, 252, 221)),
    ("2", (1.67325, 0.98960, 4.37279), (206, 88, 255), (96, 117, 35)),
    ("2", (4.42751, 1.73077, 1.54781), (86, 21, 255), (63, 241, 2)),
    ("1", (1.18535, 1.04523, 2.75615), (229, 255, 198), (233, 118, 243)),
    ("1", (0.67607, 0.89147, 3.23202), (255, 200, 212), (201, 145, 240)),
    ("1", (1.13500, 0.34646, 2.70580), (255, 108, 81), (231, 211, 232)),
]
WLENTHE_GOLDEN = [
    (
        "432",
        (0.971450157572, 0.211436555975, 0.107606571128),
        (0.9483644693, 0.5146662773, 0.5536637231),
    ),
    (
        "432",
        (-0.409062099262, 0.030782037348, -0.911987206667),
        (0.9798970001, 0.9230766798, 0.2130503868),
    ),
    (
        "432",
        (0.188783584349, 0.565584731183, -0.802791797500),
        (0.7408686368, 0.9214219136, 0.8583034638),
    ),
    (
        "23",
        (0.588307844527, 0.314217394909, 0.745091476803),
        (0.5523322105, 0.8541233972, 0.9441081684),
    ),
    (
        "23",
        (-0.859189866534, 0.297077912385, 0.416578308628),
        (0.4445818563, 0.1378167583, 0.4628638793),
    ),
    (
        "23",
        (-0.064559583195, 0.748972580953, 0.659448355216),
        (0.3418824227, 0.9669315582, 0.3980781414),
    ),
    (
        "622",
        (0.578843887395, -0.192075907879, -0.792493911420),
        (0.9359503477, 0.6224990161, 0.7134841567),
    ),
    (
        "622",
        (-0.803406008393, 0.567179460495, 0.181235331186),
        (0.5081898996, 0.5076072146, 0.9491531603),
    ),
    (
        "622",
        (-0.312167286245, 0.120930335649, -0.942299017997),
        (0.9727412297, 0.2849856624, 0.4197947902),
    ),
    (
        "6",
        (0.320078605076, -0.869153312753, -0.376990988624),
        (0.2412100296, 0.3318301669, 0.1936092061),
    ),
    (
        "6",
        (0.286245360894, -0.459709140994, 0.840673003643),
        (0.9894441765, 0.625822076, 0.1138855499),
    ),
    (
        "6",
        (0.006092439645, 0.676222693419, 0.736672078393),
        (0.9963221474, 0.0401858463, 0.7788350716),
    ),
    (
        "32",
        (0.177593061291, 0.414100645227, -0.892738125210),
        (0.970629393, 0.3058240262, 0.5426168911),
    ),
    (
        "32",
        (0.208968111967, -0.924618527219, -0.318453932782),
        (0.7716784412, 0.917460588, 0.8783918189),
    ),
    (
        "32",
        (-0.733287596032, 0.572727865128, -0.366431567978),
        (0.2684663894, 0.392494158, 0.165129651),
    ),
    (
        "3",
        (0.522529329414, -0.518576306887, -0.676787790846),
        (0.9424228515, 0.8883485052, 0.5670460732),
    ),
    (
        "3",
        (-0.189630911352, 0.610408845954, -0.769052116726),
        (0.9574439641, 0.4318960707, 0.8175512806),
    ),
    (
        "3",
        (-0.550861881647, -0.032553619698, -0.833961299578),
        (0.9899284015, 0.7616213948, 0.1087588414),
    ),
    (
        "42",
        (-0.710499459025, 0.641039900946, -0.290272913170),
        (0.5942406174, 0.2126826063, 0.979933069),
    ),
    (
        "42",
        (0.574537647889, -0.514971292537, 0.636169049090),
        (0.9826511021, 0.1848181922, 0.9447662087),
    ),
    (
        "42",
        (0.610893731088, 0.675988181544, 0.412127198484),
        (0.7663357131, 0.2017492438, 0.9810030035),
    ),
    (
        "4",
        (0.017845585390, -0.019258949538, 0.999655254548),
        (0.9996500286, 0.0038472355, 0.0301498718),
    ),
    (
        "4",
        (0.991966791607, 0.070212143009, 0.105224233531),
        (0.2926995185, 0.9723542366, 0.2888176331),
    ),
    (
        "4",
        (-0.702190683252, 0.433052530080, 0.565149317036),
        (0.3922185488, 0.1652465838, 0.381443066),
    ),
    (
        "222",
        (-0.683045614035, -0.703538129201, 0.196170308429),
        (0.4474294483, 0.9457987592, 0.9557672585),
    ),
    (
        "222",
        (-0.098740343585, -0.777563738882, -0.621003201702),
        (0.9004091644, 0.2393245514, 0.9773069013),
    ),
    (
        "222",
        (0.778492164538, 0.055432046538, 0.625201757811),
        (0.9049678585, 0.9871931835, 0.1375946903),
    ),
    (
        "2",
        (-0.212796323991, -0.600025170864, -0.771159852966),
        (0.9524498701, 0.477831132, 0.8823467953),
    ),
    (
        "2",
        (0.306671568390, -0.119354790546, -0.944302379069),
        (0.7322679428, 0.3296625214, 0.0591430525),
    ),
    (
        "2",
        (0.563097466314, 0.756769804664, -0.331995039390),
        (0.1625056163, 0.3405880643, 0.3987365212),
    ),
    (
        "1",
        (-0.917929148711, -0.013454455060, -0.396516147952),
        (0.9637722428, 0.3864341154, 0.3722563212),
    ),
    (
        "1",
        (-0.283003612081, -0.551245789532, 0.784880267985),
        (0.7166510397, 0.6982757239, 0.9267702005),
    ),
    (
        "1",
        (-0.018253951400, -0.995792700364, 0.089798057659),
        (0.6834399523, 0.0884919291, 0.9918340375),
    ),
]


def _f64():
    torch.set_default_dtype(torch.float64)


def _random_directions(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(n, 3, generator=g, dtype=torch.float64)
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True)


def _key_supports(key, orb):
    return orb in tex.get_ipf_color_key(key).supported


def _bunge_passive_z(e):
    """Crystal direction parallel to sample z for TSL/EDAX Bunge angles (radians)."""
    phi1, Phi, phi2 = e
    return torch.tensor(
        [math.sin(phi2) * math.sin(Phi), math.cos(phi2) * math.sin(Phi), math.cos(Phi)],
        dtype=torch.float64,
    )


# --------------------------------------------------------------------------
# names and sectors
# --------------------------------------------------------------------------


def test_laue_names_round_trip():
    """Laue symbols and orbifolds resolve to each other; unknown names raise."""
    for laue, orb in tex.LAUE_GROUPS.items():
        assert tex.laue_orbifold(laue) == orb
        assert tex.laue_orbifold(orb) == orb
        assert tex.laue_name(orb) == laue
    with pytest.raises(ValueError):
        tex.laue_orbifold("m3m3")


def test_cubic_sector_geometry():
    """The m-3m sector is the standard [001]-[101]-[111] triangle (MTEX center)."""
    s = tex.fundamental_sector("m-3m")
    expect = {(0.0, 0.0, 1.0), (1 / math.sqrt(2), 0.0, 1 / math.sqrt(2))}
    got = {tuple(round(x, 6) for x in v.tolist()) for v in s.vertices}
    assert {tuple(round(x, 6) for x in e) for e in expect} <= got
    assert len(got) == 3
    c = torch.tensor([0.0, 0.0, 1.0]) + torch.tensor([1.0, 0, 1]) / math.sqrt(2)
    c = c + torch.tensor([1.0, 1, 1]) / math.sqrt(3)
    assert torch.allclose(s.center, c / c.norm(), atol=1e-12)


@pytest.mark.parametrize("orb", ORBIFOLDS)
def test_sector_is_a_fundamental_domain(orb):
    """A generic direction has exactly one Laue-group image inside the sector."""
    _f64()
    v = _random_directions(2000, seed=1)
    ops = symmetry(orb).data  # data-ok: test assertion
    ops = torch.cat([ops, -ops])
    cand = (ops @ v.unsqueeze(-2).unsqueeze(-1)).squeeze(-1)  # (n, S, 3)
    n = tex.fundamental_sector(orb).normals
    inside = (cand @ n.T > 1e-9).all(dim=-1)  # strict interior
    # distinct images only (operators that fix v give duplicates)
    counts = []
    for row, mask in zip(cand, inside, strict=True):
        pts = row[mask]
        uniq = []
        for p in pts:
            if all((p - q).norm() > 1e-9 for q in uniq):
                uniq.append(p)
        counts.append(len(uniq))
    assert all(c == 1 for c in counts)


@pytest.mark.parametrize("orb", ORBIFOLDS)
def test_reduce_keeps_batch_shape_and_order(orb):
    """Reduction returns one in-sector, symmetry-equivalent direction per input."""
    _f64()
    v = _random_directions(77, seed=2).reshape(7, 11, 3)
    h = tex.reduce_to_fundamental_sector(Vec(v), orb).data  # data-ok: test assertion
    assert h.shape == v.shape
    assert tex.fundamental_sector(orb).contains(h).all()
    ops = symmetry(orb).data  # data-ok: test assertion
    ops = torch.cat([ops, -ops])
    images = (ops @ v.unsqueeze(-2).unsqueeze(-1)).squeeze(-1)  # (7, 11, S, 3)
    dist = (images - h.unsqueeze(-2)).norm(dim=-1).min(dim=-1).values
    assert (dist < 1e-10).all()


def test_reduce_matches_inverse_pole_figure_points():
    """For m-3m the reduced points equal the (ragged) inverse_pole_figure_points set."""
    _f64()
    o = MRP.rand(200)
    d = torch.tensor([0.0, 0.0, 1.0])
    ragged = tex.inverse_pole_figure_points(o, d, crystal_symmetry="432")
    h = tex.reduce_to_fundamental_sector(tex.ipf_crystal_directions(o, d), "432")
    ours = tex.StereographicProjection()(h.data)  # data-ok: test assertion
    assert ragged.shape[0] == ours.shape[0]
    a = ragged[torch.argsort(ragged[:, 0] * 1e3 + ragged[:, 1])]
    b = ours[torch.argsort(ours[:, 0] * 1e3 + ours[:, 1])]
    assert torch.allclose(a, b, atol=1e-8)


# --------------------------------------------------------------------------
# keys: general properties
# --------------------------------------------------------------------------


def _pairs():
    return [(k, o) for k in KEYS for o in ORBIFOLDS if _key_supports(k, o)]


@pytest.mark.parametrize(("key", "orb"), _pairs())
def test_key_range_and_symmetry_invariance(key, orb):
    """RGB is finite, in [0, 1], and identical for symmetry-equivalent orientations."""
    _f64()
    o = MRP.rand(300)
    R = euler_rodrigues(o).data  # data-ok: test assertion
    d = [0.3, -0.2, 0.9]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rgb = tex.ipf_rgb(R2(R), d, orb, key=key)
        assert rgb.shape == (300, 3)
        assert torch.isfinite(rgb).all()
        assert (rgb >= 0).all() and (rgb <= 1).all()
        for S in symmetry(orb).data:  # data-ok: test assertion
            rgb2 = tex.ipf_rgb(R2(R @ S), d, orb, key=key)
            assert torch.allclose(rgb, rgb2, atol=1e-8)
        # inversion: c -> -c
        c = tex.ipf_crystal_directions(R2(R), d).data  # data-ok: test assertion
        k = tex.get_ipf_color_key(key)
        assert torch.allclose(k(c, orb), k(-c, orb), atol=1e-8)


@pytest.mark.parametrize("key", KEYS)
def test_key_batch_shape(key):
    """Arbitrary batch shapes are preserved."""
    _f64()
    orb = "432"
    o = MRP.rand(4, 5, 6)
    rgb = tex.ipf_rgb(o, [0, 0, 1], orb, key=key)
    assert rgb.shape == (4, 5, 6, 3)


@pytest.mark.parametrize("key", [k for k in KEYS if k != "mtex_spot"])
@pytest.mark.parametrize("orb", CONTINUOUS)
def test_key_continuity(key, orb):
    """Mirror-bounded sectors: a tiny rotation gives a tiny color change everywhere."""
    _f64()
    if not _key_supports(key, orb):
        pytest.skip("unsupported group")
    v = _random_directions(20000, seed=3)
    w = v + 1e-7 * _random_directions(20000, seed=4)
    k = tex.get_ipf_color_key(key)
    diff = (k(v, orb) - k(w, orb)).abs().max()
    assert diff < 0.02


def test_unknown_key_and_unsupported_group():
    """Bad key names and unsupported groups raise."""
    with pytest.raises(ValueError):
        tex.get_ipf_color_key("bruker")
    with pytest.raises(ValueError):
        tex.get_ipf_color_key("corner_cosine")(torch.tensor([[0.0, 0.0, 1.0]]), "622")


def test_discontinuous_group_warns():
    """Keys warn on groups where they are not continuous (as MTEX does)."""
    with pytest.warns(UserWarning):
        tex.get_ipf_color_key("mtex_tsl")(torch.tensor([[0.0, 0.0, 1.0]]), "-3")


# --------------------------------------------------------------------------
# keys: reference values
# --------------------------------------------------------------------------


def test_tsl_corners():
    """EDAX/TSL classic key: m-3m corners are pure red, green and blue."""
    _f64()
    d = torch.tensor([[0.0, 0, 1], [1.0, 0, 1], [1.0, 1, 1]])
    rgb = tex.get_ipf_color_key("tsl")(d, "m-3m")
    assert torch.allclose(rgb, torch.eye(3), atol=1e-6)  # sqrt of round-off


def test_hkl_101_is_dark_green():
    """MTEX HKL key: [101] is (0.18, 0.82, 0) in m-3m (global theta_max = 54.7 deg)."""
    _f64()
    rgb = tex.get_ipf_color_key("hkl")(torch.tensor([[1.0, 0, 1]]), "432")[0]
    t = 45.0 / math.degrees(math.acos(1 / math.sqrt(3)))
    assert torch.allclose(rgb, torch.tensor([1 - t, t, 0.0]), atol=1e-12)


def test_mtex_tsl_center_is_white():
    """MTEX TSL key is white at the sector center and saturated at the corners."""
    _f64()
    s = tex.fundamental_sector("432")
    k = tex.get_ipf_color_key("mtex_tsl")
    assert torch.allclose(k(s.center[None], "432")[0], torch.ones(3), atol=1e-6)
    corners = k(s.vertices, "432")
    assert torch.allclose(corners.max(dim=-1).values, torch.ones(3), atol=1e-6)
    assert torch.allclose(corners.min(dim=-1).values, torch.zeros(3), atol=1e-6)


def test_mtex_hsv_center_light_gray_and_edge_saturated():
    """MTEX HSV key: (0.9, 0.9, 0.9) at the white center, saturated on the boundary."""
    _f64()
    s = tex.fundamental_sector("432")
    k = tex.get_ipf_color_key("mtex_hsv")
    assert torch.allclose(k(s.center[None], "432")[0], torch.full((3,), 0.9), atol=1e-6)
    edge = torch.tensor([[1.0, 0.0, 2.0]])  # on the y = 0 boundary
    rgb = k(edge, "432")[0]
    assert rgb.max() == pytest.approx(1.0, abs=1e-6)
    assert rgb.min() == pytest.approx(0.0, abs=1e-6)


def test_corner_cosine_formula():
    """The corner_cosine key equals the rescaled corner cosines on the m-3m triangle."""
    _f64()
    v = tex.reduce_to_fundamental_sector(
        Vec(_random_directions(500, seed=5)), "432"
    ).data  # data-ok: test assertion
    corners = torch.tensor([[0.0, 0, 1], [1.0, 0, 1], [1.0, 1, 1]])
    corners = corners / corners.norm(dim=-1, keepdim=True)
    colors = v @ corners.T
    for i in range(3):
        mf = min(float(corners[i] @ corners[k]) for k in range(3))
        colors[:, i] = (colors[:, i] - mf) / (1 - mf)
    expect = colors.clamp(0, 1)
    assert torch.allclose(tex.get_ipf_color_key("corner_cosine")(v, "432"), expect, atol=1e-12)


@pytest.mark.parametrize(("orb", "euler", "tsl_rgb", "pu_rgb"), EDAX_GOLDEN)
def test_matches_edax_oim(orb, euler, tsl_rgb, pu_rgb):
    """EDAX OIM output (EbsdLib AllLaueClasses_RandO maps) within one 8-bit level."""
    _f64()
    c = _bunge_passive_z(euler)[None]
    if orb == "32":  # EDAX -3m has its 2-fold axes along x
        F = tex.frame_rotation_z(-30.0).data  # data-ok: test assertion
        c = c @ F.T
    tsl = tex.get_ipf_color_key("tsl")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = tsl(c, orb)[0] * 255
    assert (got - torch.tensor(tsl_rgb, dtype=torch.float64)).abs().max() <= 1.01
    if orb not in ("4", "42"):  # OIM departs from the reference code for tetragonal
        pu = tex.get_ipf_color_key("oim_pu")(c, orb)[0] * 255
        assert (pu - torch.tensor(pu_rgb, dtype=torch.float64)).abs().max() <= 1.01


@pytest.mark.parametrize(("orb", "direction", "rgb"), WLENTHE_GOLDEN)
def test_oim_pu_matches_reference_code(orb, direction, rgb):
    """The torch port matches W. Lenthe's compiled orientation_coloring.hpp."""
    _f64()
    got = tex.get_ipf_color_key("oim_pu")(torch.tensor([direction]), orb)[0]
    assert torch.allclose(got, torch.tensor(rgb, dtype=torch.float64), atol=1e-8)


def test_spot_key():
    """MTEX spot key: the center color at the center, white far away."""
    _f64()
    k = tex.get_ipf_color_key("mtex_spot")
    rgb = k(torch.tensor([[0.0, 0, 1], [1.0, 1, 1]]), "432")
    assert torch.allclose(rgb[0], torch.tensor([1.0, 0, 0]), atol=1e-12)
    assert torch.allclose(rgb[1], torch.ones(3), atol=1e-3)


# --------------------------------------------------------------------------
# API, frames, dtypes and devices
# --------------------------------------------------------------------------


def test_ipf_rgb_mrp_and_matrix_agree():
    """MRP and rotation-matrix inputs give the same colors."""
    _f64()
    o = MRP.rand(50)
    a = tex.ipf_rgb(o, [1, 0, 0], "m-3m", key="oim_pu")
    b = tex.ipf_rgb(euler_rodrigues(o), [1, 0, 0], "m-3m", key="oim_pu")
    assert torch.allclose(a, b, atol=1e-12)


def test_crystal_frame_rotation():
    """crystal_frame rotates the crystal direction before the reduction."""
    _f64()
    o = MRP.rand(50)
    F = tex.frame_rotation_z(-30.0)
    a = tex.ipf_rgb(o, [0, 0, 1], "-3m", key="tsl", crystal_frame=F)
    c = tex.ipf_crystal_directions(o, [0, 0, 1]).data  # data-ok: test assertion
    b = tex.get_ipf_color_key("tsl")(c @ F.data.T, "-3m")  # data-ok: test assertion
    assert torch.allclose(a, b, atol=1e-12)


def _boundary_points(orb, n=2000, dtype=torch.float64):
    """Directions exactly on each sector edge, each with a random equivalent image."""
    sector = tex.fundamental_sector(orb)
    v = tex.reduce_to_fundamental_sector(torch.randn(n, 3, dtype=dtype), orb).data  # data-ok: test
    ops = laue_operators(orb, dtype=dtype, device="cpu")
    pts, imgs = [], []
    for normal in sector.normals.to(dtype):
        b = v - (v @ normal)[:, None] * normal
        b = tex.reduce_to_fundamental_sector(b, orb).data  # data-ok: test assertion
        idx = torch.randint(ops.shape[0], (b.shape[0],))
        pts.append(b)
        imgs.append((ops[idx] @ b.unsqueeze(-1)).squeeze(-1))
    return torch.cat(pts), torch.cat(imgs)


@pytest.mark.parametrize("orb", ORBIFOLDS)
def test_reduce_is_independent_of_the_representative(orb):
    """Equivalent directions on a sector edge reduce to the same direction."""
    _f64()
    pts, imgs = _boundary_points(orb)
    a = tex.reduce_to_fundamental_sector(pts, orb).data  # data-ok: test assertion
    b = tex.reduce_to_fundamental_sector(imgs, orb).data  # data-ok: test assertion
    assert torch.allclose(a, b, atol=1e-10)


def test_antipodal_equator_same_color():
    """[100] and [-100] are equivalent under inversion and get one color on -1."""
    _f64()
    v = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    for key in KEYS:
        if _key_supports(key, "1"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rgb = tex.get_ipf_color_key(key)(v, "1")
            assert torch.allclose(rgb[0], rgb[1], atol=1e-12), key
            assert torch.allclose(rgb[2], rgb[3], atol=1e-12), key


@pytest.mark.parametrize("orb", ORBIFOLDS)
def test_float32_boundary_points(orb):
    """float32 edge points reduce to the float64 direction (dtype-scaled tolerance)."""
    _f64()
    _, imgs = _boundary_points(orb)
    a = tex.reduce_to_fundamental_sector(imgs, orb).data  # data-ok: test assertion
    b = tex.reduce_to_fundamental_sector(imgs.float(), orb).data  # data-ok: test assertion
    assert b.dtype == torch.float32
    assert (a - b.double()).norm(dim=-1).max() < 1e-4


def test_integer_and_raw_inputs():
    """Integer directions, raw MRP tensors and batched sample directions are accepted."""
    _f64()
    r = tex.reduce_to_fundamental_sector(torch.tensor([1, 2, 3]), "432").data  # data-ok: test
    assert torch.allclose(r, torch.tensor([2.0, 1.0, 3.0]) / math.sqrt(14.0))
    o = MRP.rand(20)
    raw = o.data  # data-ok: test assertion
    expected = tex.ipf_rgb(o, [0, 0, 1], "432")
    assert torch.allclose(tex.ipf_rgb(raw, [0, 0, 1], "432"), expected, atol=1e-12)
    d = torch.tensor([[0.0, 0.0, 1.0]]).expand(20, 3)
    assert torch.allclose(tex.ipf_rgb(o, d, "432"), expected, atol=1e-12)
    # one sample direction per orientation
    d2 = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]).repeat(10, 1)
    rgb = tex.ipf_rgb(o, d2, "432")
    assert torch.allclose(rgb[1::2], tex.ipf_rgb(o, [1, 0, 0], "432")[1::2], atol=1e-12)


def test_sub_batch_metadata_is_kept():
    """Vec / MRP sub-batch metadata survives the direction and reduction functions."""
    _f64()
    o = MRP(torch.rand(4, 5, 3) * 0.3, sub_batch_ndim=1)
    c = tex.ipf_crystal_directions(o, [0, 0, 1])
    assert c.sub_batch_ndim == 1
    r = tex.reduce_to_fundamental_sector(c, "432")
    assert r.sub_batch_ndim == 1
    assert r.data.shape == (4, 5, 3)  # data-ok: test assertion


@pytest.mark.parametrize("key", KEYS)
def test_float32(key):
    """float32 inputs give float32 outputs close to float64."""
    _f64()
    orb = "432"
    o = MRP.rand(200)
    a = tex.ipf_rgb(o, [0, 0, 1], orb, key=key)
    b = tex.ipf_rgb(MRP(o.data.float()), [0, 0, 1], orb, key=key)  # data-ok: test assertion
    assert b.dtype == torch.float32
    assert torch.isfinite(b).all()
    assert (a - b.double()).abs().median() < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("key", KEYS)
def test_cuda_matches_cpu(key):
    """The keys run on CUDA and agree with the CPU result."""
    _f64()
    o = MRP.rand(500)
    a = tex.ipf_rgb(o, [0, 0, 1], "432", key=key)
    oc = MRP(o.data.cuda())  # data-ok: test assertion
    b = tex.ipf_rgb(oc, [0, 0, 1], "432", key=key)
    assert b.device.type == "cuda"
    assert torch.allclose(a, b.cpu(), atol=1e-10)


def test_plots_render():
    """The color-key legend and the colored IPF scatter render for every key."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    _f64()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key in KEYS:
            for orb in ("432", "622", "2"):
                if _key_supports(key, orb):
                    tex.pretty_plot_ipf_color_key(key, orb, ngrid=40)
        tex.pretty_plot_inverse_pole_figure(
            MRP.rand(50), torch.tensor([0.0, 0, 1]), crystal_symmetry="432", color_key="tsl"
        )
        # raw MRP tensor and batched sample direction on the colored path
        raw = MRP.rand(50).data  # data-ok: test assertion
        tex.pretty_plot_inverse_pole_figure(
            raw, torch.tensor([[0.0, 0, 1]] * 50), crystal_symmetry="432", color_key="tsl"
        )
    plt.close("all")


def test_legend_direction_labels():
    """Legend labels are Miller indices; hexagonal groups use four-index directions."""
    from neml2.texture.polefigure import _direction_label  # noqa: PLC0415

    def label(v, orbifold):
        return _direction_label(torch.tensor(v, dtype=torch.float64), orbifold)

    assert label([0.0, 0.0, 1.0], "432") == r"$\mathregular{[001]}$"
    assert label([1.0, 1.0, 1.0], "432") == r"$\mathregular{[111]}$"
    assert label([-1.0, 0.0, 0.0], "2") == r"$\mathregular{[\bar{1}00]}$"
    assert label([0.0, 0.0, 1.0], "622") == r"$\mathregular{[0001]}$"
    assert label([1.0, 0.0, 0.0], "622") == r"$\mathregular{[2\bar{1}\bar{1}0]}$"
    c, s = math.cos(math.radians(30.0)), math.sin(math.radians(30.0))
    assert label([c, s, 0.0], "622") == r"$\mathregular{[10\bar{1}0]}$"
    assert label([1.0, 0.0, 1.0], "622") == ""  # depends on c/a
