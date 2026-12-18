"""Choose a center translation using camera edges and LiDAR ray evidence."""
import numpy as np


STEPS = np.array([1., .5, 0.])
# x/y corners in LiDAR coordinates, and heights from the bottom face.
CORNERS = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (0., 1.)])


def candidates(before, refined):
    output = np.broadcast_to(refined, (len(STEPS), *refined.shape)).copy()
    output[1, :, :3] = (before[:, :3] + refined[:, :3]) * .5
    output[2, :, :3] = before[:, :3]
    return output


def edge_evidence(boxes, image_box, lidar_to_cam, projection, size):
    """Measure residuals on observed image edges, masking canvas clipping."""
    corners = CORNERS[None] * boxes[:, None, 3:6]
    c, s = np.cos(boxes[:, 6, None]), np.sin(boxes[:, 6, None])
    x, y = corners[:, :, 0].copy(), corners[:, :, 1].copy()
    corners[:, :, 0] = c * x - s * y
    corners[:, :, 1] = s * x + c * y
    corners += boxes[:, None, :3]
    matrix = projection[:3] @ lidar_to_cam
    projected = corners @ matrix[:, :3].T + matrix[:, 3]
    if (projected[:, :, 2] <= .1).any():
        return np.zeros((len(boxes), 12))
    uv = projected[:, :, :2] / projected[:, :, 2, None]
    bounds = np.column_stack([uv.min(axis=1), uv.max(axis=1)])
    height, width = size
    visible = (image_box > [1, 1, -np.inf, -np.inf]) & (
        image_box < [np.inf, np.inf, width - 1, height - 1])
    span = np.maximum(image_box[2:] - image_box[:2], 8.)
    residual = np.clip((bounds - image_box) / np.tile(span, 2), -.5, .5) * visible
    # Keep the signed, absolute and squared residual per edge.
    return np.column_stack([residual, abs(residual), residual**2])


def ray_evidence(boxes, cloud):
    """Compare how three boxes explain the same local set of observed rays."""
    original = boxes[-1]
    half = original[3:6] * .5
    center = original[:3] + [0., 0., half[2]]
    offsets = boxes[:, :3] - original[:3]
    reach = np.linalg.norm(half[:2]) + np.linalg.norm(offsets[:, :2], axis=1).max() + .85
    near = ((abs(cloud[:, 0] - center[0]) < reach) & (abs(cloud[:, 1] - center[1]) < reach)
            & (cloud[:, 2] > center[2] - .38 * original[5])
            & (cloud[:, 2] < center[2] + half[2] + .85))
    points = cloud[near, :3].astype(np.float64)
    if not len(points):
        return np.zeros((len(boxes), 7)), 0
    c, s = np.cos(original[6]), np.sin(original[6])
    rotate = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    rays = points @ rotate
    origin = -center @ rotate
    offsets = offsets @ rotate
    relative = rays + origin
    near = (abs(relative) < half + .85 + abs(offsets).max(axis=0)).all(axis=1)
    rays = rays[near]
    if not len(rays):
        return np.zeros((len(boxes), 7)), 0
    distance = np.linalg.norm(rays, axis=1)
    directions = np.where(abs(rays) > 1e-10, rays, 1e-10)
    tolerance = .12
    features = []
    for offset in offsets:
        lower = (offset - half - origin) / directions
        upper = (offset + half - origin) / directions
        start = np.maximum(np.minimum(lower, upper).max(axis=1), 0.)
        end = np.maximum(lower, upper).min(axis=1)
        hit = end > start
        # A nearer return can occlude the candidate. Penalize only free space
        # along rays that reach the front of the box before their return.
        residual = (1. - start) * distance
        visible = hit & (residual >= -tolerance)
        support = np.exp(-np.minimum(abs(residual), 6.) / .20) * visible
        penetration = np.maximum(0., (np.minimum(end, 1.) - start) * distance - tolerance) * visible
        disallowed = (penetration > 0)
        within = visible & (end >= 1.) & (residual >= 0.)
        features.append([support.mean(), visible.mean(), (hit & ~visible).mean(), within.mean(),
                         disallowed.mean(), np.minimum(penetration, 2.).mean(),
                         (np.minimum(abs(residual), 1.) * visible).mean()])
    return np.asarray(features), len(rays)


def describe(steps, image_box, cloud, transform, projection, size):
    """Return observable step differences, with the full C step as reference."""
    camera = edge_evidence(steps, image_box, transform, projection, size)
    lidar, ray_count = ray_evidence(steps, cloud)
    center = steps[-1, :3]
    motion = steps[:, :3] - steps[0, :3]
    distance = np.linalg.norm(center[:2])
    magnitude = np.linalg.norm(motion, axis=1)
    context = np.column_stack([1. - STEPS, magnitude, motion[:, 2],
                               magnitude * np.minimum(distance / 40., 2.),
                               magnitude * np.log1p(ray_count)])
    camera = camera - camera[:1]
    lidar = lidar - lidar[:1]
    # The effect of edge evidence can vary with measured ray support.
    occupancy = min(np.log1p(ray_count) / 5., 1.)
    interaction = np.column_stack([camera[:, 4:8] * occupancy,
                                   camera[:, 4:8].mean(axis=1) * lidar[:, [0, 5]].T]).T if False else None
    joint = np.column_stack([camera[:, 4:8] * occupancy,
                             camera[:, 4:8].mean(axis=1)[:, None] * lidar[:, [0, 5]]])
    return np.column_stack([context, camera, lidar, joint])


def describe_batch(positions, image_boxes, cloud, transform, projection, size):
    rows = [describe(steps, image_box, cloud, transform, projection, size)
            for steps, image_box in zip(positions.transpose(1, 0, 2), image_boxes, strict=True)]
    return np.asarray(rows).reshape(-1, 3, 30)


COLUMNS = {
    'context': np.arange(0, 5),
    'camera': np.arange(0, 17),
    'lidar': np.r_[0:5, 17:24],
    'joint': np.arange(0, 30),
}
PRIOR_COLUMNS = {
    'step_prior': np.r_[0:5, 30:32],
    'camera_with_prior': np.r_[0:17, 30:32],
    'joint_with_prior': np.arange(32),
}


def action_features(descriptors, mode):
    if mode in COLUMNS:
        return descriptors[:, :, COLUMNS[mode]]
    # The term at t=1/2 allows an interior step preference even when
    # neither sensor provides a reliable difference between positions.
    middle = np.broadcast_to(4 * STEPS * (1 - STEPS), descriptors.shape[:2])
    movement = (2 * descriptors[:, 1:2, 1]) ** 2
    extended = np.concatenate([descriptors, middle[:, :, None], (middle * movement)[:, :, None]], axis=2)
    return extended[:, :, PRIOR_COLUMNS[mode]]


def fit(descriptors, ious, mode, ridge=.05, *, threshold_weight=.20):
    """Fit a shared action-value model by regularized least squares."""
    target = ious + threshold_weight / (1. + np.exp((.70 - ious) / .04))
    values = (target[:, 1:] - target[:, :1]).reshape(-1)
    features = action_features(descriptors, mode)
    x = features[:, 1:].reshape(-1, features.shape[-1])
    scale = np.maximum(np.sqrt(np.mean(x**2, axis=0)), .003)
    z = x / scale
    system = z.T @ z + len(z) * ridge * np.eye(z.shape[1])
    coeff = np.linalg.solve(system, z.T @ values) / scale
    return coeff


def select(descriptors, coefficients, mode):
    values = action_features(descriptors, mode) @ coefficients
    return values.argmax(axis=1)


class CenterStepSelection:
    def __init__(self, coefficients, mode='joint'):
        self.mode = mode
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        columns = (COLUMNS | PRIOR_COLUMNS)[mode]
        if self.coefficients.shape != columns.shape or not np.isfinite(self.coefficients).all():
            raise ValueError('Unexpected center-step coefficients')

    def __call__(self, before, refined, image_boxes, cloud, transform, projection, size):
        positions = candidates(before, refined.astype(before.dtype))
        desc = describe_batch(positions, image_boxes, cloud, transform, projection, size)
        choices = select(desc, self.coefficients, self.mode)
        return positions[choices, np.arange(len(choices))]
