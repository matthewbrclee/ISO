CAM_CORE = r'''
# ======================= camera model =======================
# A game camera sits on a fixed tripod: its position never changes, it only pans, tilts and zooms.
# So every frame is described by 4 numbers (3 for direction, 1 for zoom) plus ONE camera position shared by the whole clip.
# This can't produce a squashed or skewed court the way a free-form 8-number map can.
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as _Rot

_PPX, _PPY = W / 2.0, H / 2.0

def _K(f):
    return np.array([[f, 0, _PPX], [0, f, _PPY], [0, 0, 1.0]])

def cam_R(p):
    return _Rot.from_rotvec(np.asarray(p[:3], float)).as_matrix()

def cam_floorH(p, C=None):
    """court feet (x, y) on the floor -> picture pixels"""
    C = CAM_C if C is None else C
    R = cam_R(p)
    return _K(np.exp(p[3])) @ np.column_stack([R[:, 0], R[:, 1], -R @ C])

def cam_project(p, P3, C=None):
    """Nx3 points (x, y, internal height) -> pixels. Use height = CAM_UP * feet above the floor."""
    C = CAM_C if C is None else C
    q = (np.atleast_2d(P3) - C) @ cam_R(p).T @ _K(np.exp(p[3])).T
    return q[:, :2] / q[:, 2:3]

def cam_mat(p):
    """picture pixels -> court feet (the matrix the rest of the notebook uses)"""
    return np.linalg.inv(cam_floorH(p))

def _decompose(Hf):
    """court->pixel floor matrix -> (rotvec, log focal, camera position) or None"""
    T = np.array([[1, 0, -_PPX], [0, 1, -_PPY], [0, 0, 1.0]])
    h = T @ Hf
    h1, h2 = h[:, 0], h[:, 1]
    den = h1[2] * h2[2]
    if abs(den) < 1e-15:
        return None
    f2 = -(h1[0] * h2[0] + h1[1] * h2[1]) / den
    if not f2 > 0:
        return None
    f = float(np.sqrt(f2))
    A = np.linalg.inv(_K(f)) @ Hf
    lam = 2.0 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    if (A @ np.array([47.0, 25.0, 1.0]))[2] * lam < 0:
        lam = -lam                                   # the court must be in front of the camera
    r1, r2, t = A[:, 0] * lam, A[:, 1] * lam, A[:, 2] * lam
    Rm = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(Rm)
    Rm = U @ Vt
    if np.linalg.det(Rm) < 0:
        return None
    C = -Rm.T @ t
    return np.r_[_Rot.from_matrix(Rm).as_rotvec(), np.log(f)], C
'''
