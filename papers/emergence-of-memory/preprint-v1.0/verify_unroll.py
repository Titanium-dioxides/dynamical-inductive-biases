"""Compare Eq. (6) with the online update (5) in double precision."""

import numpy as np


def check(dim, fixed, rng):
    directions = rng.exponential(size=(320, dim))
    if fixed:
        directions[:] = directions[0]
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    if not fixed:
        directions[::7] = 0
        directions[::11] = np.eye(dim)[0]
        directions[1::11] = np.eye(dim)[-1]

    inputs = rng.normal(size=len(directions))
    inputs[::5] = 0
    errors = []
    scalar_errors = []
    for t, (a, u) in enumerate(zip(inputs, directions)):
        if t in (0, 1, 31, 64, 105, 237, 302):
            trace = np.zeros(dim)
            writes = []
            scalar = 0.0

        eta = trace @ u
        expanded = 0.0
        retention = 1.0
        # The newest write has no intervening step. Its product is one.
        for weight, direction, keep in reversed(writes):
            expanded += weight * retention * (direction @ u)
            retention *= keep
        errors.append(abs(eta - expanded))
        if fixed:
            scalar_errors.append(abs(eta - scalar))
        assert -1e-14 <= eta <= 1 + 1e-14

        y = a * (1 + 0.6 * eta)
        f = np.exp(np.log(0.65) * a**2 / 5)
        w = (1 - f) * y**2 / (1 + y**2)
        updated = f * trace + w * u
        if a == 0:
            assert y == 0 and np.array_equal(trace, updated)
        trace = updated
        writes.append((w, u, f))

        if fixed:
            y_scalar = a * (1 + 0.6 * scalar)
            scalar = f * scalar + (1 - f) * y_scalar**2 / (1 + y_scalar**2)

    return len(errors), max(errors), max(scalar_errors, default=0.0)


if __name__ == "__main__":
    random = np.random.default_rng(97118)
    cases = [check(d, c, random) for d in (1, 2, 8) for c in (True, False)]
    n, expansion, reduction = zip(*cases)
    assert max(expansion) < 1e-13 and max(reduction) < 1e-13
    print(f"{sum(n)} reads, max error Eq. (6) {max(expansion):.3g}, "
          f"constant direction {max(reduction):.3g}")
