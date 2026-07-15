import hashlib

from radial_warp.tests.helpers import make_effective
from radial_warp.warp_adapter import FixedRxRadialWarpAdapter


def digest(effective):
    checksum = hashlib.sha256()
    for name in ("means3d", "scales", "rotations", "signal", "opacity"):
        checksum.update(getattr(effective, name).numpy().tobytes())
    return checksum.hexdigest()


def test_adapter_does_not_mutate_source_tensors():
    effective = make_effective()
    before = digest(effective)
    _ = FixedRxRadialWarpAdapter([0.0, 0.0, 0.0], 0.67).warp_effective_primitives(effective)
    assert digest(effective) == before
