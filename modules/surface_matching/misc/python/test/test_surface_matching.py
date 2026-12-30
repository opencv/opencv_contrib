#!/usr/bin/env python
from __future__ import print_function

import numpy as np
import cv2 as cv

from tests_common import NewOpenCVTests

class surface_matching_test(NewOpenCVTests):

    def test_point_cloud_layouts_issue_3981(self):
        u, v = np.meshgrid(np.linspace(0.3, 1.3, 13), np.linspace(0.2, 1.4, 15))
        a, b, c = 10.0, 17.0, 25.0
        pts = np.stack([a * np.sin(u) * np.cos(v), b * np.sin(u) * np.sin(v), c * np.cos(u)], axis=-1).reshape(-1, 3)
        normals = pts / np.array([a * a, b * b, c * c])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        model = np.hstack([pts, normals]).astype(np.float32)

        # the scene is the model after a small rotation and shift
        pose_ref = np.eye(4)
        pose_ref[:2, :2] = [[np.cos(0.05), -np.sin(0.05)], [np.sin(0.05), np.cos(0.05)]]
        pose_ref[:3, 3] = [0.3, -0.2, 0.4]
        R = pose_ref[:3, :3]
        scene = np.hstack([pts.dot(R.T) + pose_ref[:3, 3], normals.dot(R.T)]).astype(np.float32)

        detector = cv.ppf_match_3d_PPF3DDetector(0.08, 0.08)
        detector.trainModel(model)
        ref = detector.match(model, 0.2, 0.08)
        self.assertTrue(len(ref) > 0)

        for layout in [(-1, 1, 6), (1, -1, 6)]:
            pc = model.reshape(layout)
            detector = cv.ppf_match_3d_PPF3DDetector(0.08, 0.08)
            detector.trainModel(pc)
            poses = detector.match(pc, 0.2, 0.08)
            self.assertEqual(len(ref), len(poses))
            self.assertLess(cv.norm(ref[0].pose, poses[0].pose, cv.NORM_INF), 1e-5)

            icp = cv.ppf_match_3d_ICP(50, 0.0001, 2.5, 3)
            _, residual, pose = icp.registerModelToScene(pc, scene.reshape(layout))
            self.assertLess(residual, 1e-5)
            self.assertLess(cv.norm(pose, pose_ref, cv.NORM_INF), 1e-4)

            _, refined = icp.registerModelToScene(pc, scene.reshape(layout), [poses[0]])
            self.assertEqual(len(refined), 1)

        with self.assertRaises(cv.error):
            icp.registerModelToScene(pts.astype(np.float32), model)


if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
