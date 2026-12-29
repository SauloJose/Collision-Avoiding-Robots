import math
import unittest

from coppelia_ros2_port.kinematics import (
    diff_drive_wheel_speeds,
    limit_wheel_speeds,
    wrap_angle,
)


class DifferentialDriveKinematicsTest(unittest.TestCase):
    def test_straight_motion_uses_equal_wheel_speeds(self):
        left, right = diff_drive_wheel_speeds(0.5, 0.0, 0.1, 0.4)
        self.assertAlmostEqual(left, 5.0)
        self.assertAlmostEqual(right, 5.0)

    def test_turn_in_place_uses_opposite_wheel_speeds(self):
        left, right = diff_drive_wheel_speeds(0.0, 1.0, 0.1, 0.4)
        self.assertAlmostEqual(left, -2.0)
        self.assertAlmostEqual(right, 2.0)

    def test_wheel_limit_preserves_speed_ratio(self):
        limited = limit_wheel_speeds(-4.0, 2.0, 1.0)
        self.assertEqual(limited, (-1.0, 0.5))

    def test_wrap_angle_handles_boundary_crossing(self):
        self.assertAlmostEqual(wrap_angle(2.0 * math.pi + 0.25), 0.25)
        self.assertAlmostEqual(wrap_angle(-math.pi - 0.25), math.pi - 0.25)

    def test_invalid_wheel_geometry_is_rejected(self):
        with self.assertRaises(ValueError):
            diff_drive_wheel_speeds(0.0, 0.0, 0.0, 0.4)


if __name__ == "__main__":
    unittest.main()
