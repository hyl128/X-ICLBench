"""PPT-compatible import path for the shared X5 implementation."""
from core.common.native_x5 import NativeJointView, NativeX5Arm, robot_root

X5Arm = NativeX5Arm
JointView = NativeJointView

__all__ = ['NativeJointView', 'NativeX5Arm', 'X5Arm', 'JointView', 'robot_root']
