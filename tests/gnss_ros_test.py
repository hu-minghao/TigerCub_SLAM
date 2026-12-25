#!/usr/bin/env python3
"""Run a synthetic receiver against an isolated, temporary ROS master."""
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest

import rosgraph
import rospy
from geometry_msgs.msg import PoseStamped, TransformStamped, Vector3Stamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import NavSatFix

PREFIX = "/tiger_gnss/"
NODE = sys.argv.pop(1)


class GnssRos(unittest.TestCase):
    def setUp(self):
        with socket.socket() as stream:
            stream.bind(("127.0.0.1", 0))
            port = stream.getsockname()[1]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        os.environ.update(ROS_MASTER_URI=f"http://127.0.0.1:{port}/", ROS_IP="127.0.0.1",
                          ROS_HOSTNAME="127.0.0.1", ROS_HOME=tmp.name, ROS_LOG_DIR=tmp.name)
        def launch(*cmd):
            process = subprocess.Popen(cmd)
            self.addCleanup(process.wait, 5)
            self.addCleanup(process.terminate)
            return process
        process = launch("rosmaster", "--core", "-p", str(port))
        master = rosgraph.Master("/gnss_test")
        deadline = time.monotonic() + 8
        while True:
            try:
                master.getPid()
                break
            except OSError:
                self.assertIsNone(process.poll())
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.04)
        master.setParam(PREFIX + "body_to_antenna_m", [1., 0., 0.])
        master.setParam(PREFIX + "estimate_lever_arm", True)
        launch(NODE)
        self.addCleanup(rospy.signal_shutdown, "test complete")

    def test_stream(self):
        rospy.init_node("tiger_gnss_integration_test", anonymous=True)
        poses, transforms, global_positions, arms = [], [], [], []
        subscribers = [
            rospy.Subscriber(PREFIX + "pose", PoseStamped, poses.append),
            rospy.Subscriber(PREFIX + "enu_from_odom", TransformStamped, transforms.append),
            rospy.Subscriber(PREFIX + "body_position", NavSatFix, global_positions.append),
            rospy.Subscriber(PREFIX + "lever_arm", Vector3Stamped, arms.append),
        ]
        odom = rospy.Publisher(PREFIX + "odometry", Odometry, queue_size=100)
        fixes = rospy.Publisher(PREFIX + "fix", NavSatFix, queue_size=100)
        end = time.monotonic() + 5.
        while not all(topic.get_num_connections() for topic in subscribers + [odom, fixes]):
            self.assertLess(time.monotonic(), end, "ROS connection timeout")
            time.sleep(.02)
        for i in range(105):
            stamp = rospy.Time.from_sec(100. + .1 * i)
            if i % 10 == 0 and (i < 40 or i >= 80):
                fix = NavSatFix()
                fix.header.stamp = stamp
                fix.header.frame_id = "antenna"
                fix.longitude = math.degrees((.4 * i + 1) / 6378137.)
                fix.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
                fix.position_covariance = [.01, 0, 0, 0, .01, 0, 0, 0, .09]
                fixes.publish(fix)
            msg = Odometry()
            msg.header.stamp = stamp
            msg.header.frame_id = "odom"
            msg.child_frame_id = "imu"
            msg.pose.pose.position.x = .4 * i
            msg.pose.pose.orientation.w = 1.
            odom.publish(msg)
            time.sleep(.005)
        end = time.monotonic() + 3.
        while not all(out and out[-1].header.stamp == stamp for out in
                      (poses, transforms, global_positions)):
            self.assertLess(time.monotonic(), end, "Missing final global output")
            time.sleep(.02)
        self.assertEqual(poses[-1].header.frame_id, "enu")
        self.assertEqual(transforms[-1].child_frame_id, "odom")
        self.assertAlmostEqual(poses[-1].pose.position.x, 40.6, delta=.03)
        self.assertEqual(global_positions[-1].header.frame_id, "imu")
        self.assertTrue(arms)
        self.assertEqual(arms[-1].header.frame_id, "imu")
        self.assertEqual(arms[-1].vector.x, 1.)
        self.assertAlmostEqual(global_positions[-1].longitude, math.degrees(41.6/6378137.), places=6)
        self.assertTrue(any(g.status.status < 0 for g in global_positions))
        self.assertEqual(global_positions[-1].status.status, 0)


if __name__ == "__main__":
    unittest.main()
