#!/usr/bin/env python
import numpy as np
import cv2 as cv

from tests_common import NewOpenCVTests

class omnidir_test(NewOpenCVTests):
    def test_non_contiguous_arrays_issue_3625(self):
        n, xi = 20, np.array([[0.8]])
        K = np.array([[500.0, 0.0, 500.0], [0.0, 500.0, 500.0], [0.0, 0.0, 1.0]])
        grid = np.mgrid[100:900:5j, 100:900:4j].T.reshape(-1, 2)
        # columns of a wider array are not contiguous, as in the issue
        params_f64 = np.array([[0.1, 0.1, 0.2], [-0.05, -0.2, 0.1], [0.001, 0.05, 4.0], [0.002, 0.0, 0.0]])

        for dtype in (np.float32, np.float64):
            params = params_f64.astype(dtype)
            D, rvec, tvec = params[:, :1], params[:3, 1:2], params[:3, 2:]

            points = np.hstack([grid / 1000.0 - 0.5, np.zeros((n, 2))]).astype(dtype)[:, :3].reshape(-1, 1, 3)
            expected, expected_jac = cv.omnidir.projectPoints(points.copy(), rvec.copy(), tvec.copy(), K, 0.8, D.copy())
            out = np.full((n, 3), 123.0, dtype=dtype)
            jac = np.full((2 * n, 17), 123.0, dtype=np.float64)
            cv.omnidir.projectPoints(points, rvec, tvec, K, 0.8, D, out[:, :2].reshape(-1, 1, 2), jac[:, :16])
            self.assertLess(np.abs(out[:, :2] - expected.reshape(-1, 2)).max(), 1e-6 if dtype == np.float32 else 1e-9)
            self.assertLess(np.abs(jac[:, :16] - expected_jac).max(), 1e-9)
            self.assertTrue(np.all(out[:, 2] == dtype(123.0)))
            self.assertTrue(np.all(jac[:, 16] == 123.0))

            pixels = np.hstack([grid, np.ones((n, 1))]).astype(dtype)[:, :2].reshape(-1, 1, 2)
            expected = cv.omnidir.undistortPoints(pixels.copy(), K, D.copy(), xi, np.eye(3))
            out[:, :2] = 0
            cv.omnidir.undistortPoints(pixels, K, D, xi, np.eye(3), out[:, :2].reshape(-1, 1, 2))
            self.assertLess(np.abs(out[:, :2] - expected.reshape(-1, 2)).max(), 1e-6 if dtype == np.float32 else 1e-9)
            self.assertTrue(np.all(out[:, 2] == dtype(123.0)))

            maps = [cv.omnidir.initUndistortRectifyMap(K, d, xi, np.eye(3), K, (8, 8), cv.CV_32FC1,
                                                       cv.omnidir.RECTIFY_PERSPECTIVE)[0] for d in (D, D.copy())]
            self.assertEqual(np.abs(maps[0] - maps[1]).max(), 0)

if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
