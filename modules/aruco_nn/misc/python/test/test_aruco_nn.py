import os
import shutil
import tempfile

import cv2 as cv
import numpy as np

from tests_common import NewOpenCVTests


class ArucoNNTests(NewOpenCVTests):
    def test_params(self):
        params = cv.aruco_nn.ArucoNNParams()
        self.assertTrue(params.classicRefine)
        self.assertFalse(params.skipResolvedProposals)
        self.assertFalse(params.recoverSmallMarkers)
        params.recoverSmallMarkers = True
        self.assertTrue(params.recoverSmallMarkers)
        params.levelThresholds = [0.25, 0.5, 0.75]
        np.testing.assert_allclose(params.levelThresholds, [0.25, 0.5, 0.75])
        classic = cv.aruco.DetectorParameters()
        classic.markerBorderBits = 2
        params.detectorParams = classic
        self.assertEqual(params.detectorParams.markerBorderBits, 2)

    def model_paths(self):
        return [self.find_file('cv/dnn/onnx/models/' + name, required=False)
                for name in ('aruco_yunet_w32.onnx', 'aruco_corner_hm_int8.onnx',
                             'aruco_decoder_md64.onnx')]

    def test_recover_small(self):
        d4 = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        p = cv.aruco_nn.ArucoNNParams()
        p.smallFullSize = p.fullImageSize = p.extraImageSize = 0
        p.recoverSmallMarkers = True
        detector = cv.aruco_nn.ArucoDetectorYN.create(*self.model_paths(), d4, p)
        image = np.full((1024, 2050, 4), 255, dtype=np.uint8)[:, 1:-1]
        image[111:135, 123:147, :3] = cv.aruco.generateImageMarker(d4, 7, 24)[:, :, None]
        corners, ids, _ = detector.detectMarkers(image)
        self.assertEqual(ids.ravel().tolist(), [7])
        np.testing.assert_allclose(corners[0][0, 0], [123, 111], atol=2)
        p.recoverSmallMarkers = False
        detector.setParams(p)
        empty_corners, empty_ids, _ = detector.detectMarkers(image)
        self.assertEqual(len(empty_corners), 0)
        self.assertTrue(empty_ids is None or empty_ids.size == 0)

    def test_multi_dictionary(self):
        models = self.model_paths()
        d4 = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        d5 = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_5X5_50)
        with tempfile.TemporaryDirectory() as directory:
            models[2] = shutil.copyfile(models[2], os.path.join(directory, 'decoder.onnx'))
            detector = cv.aruco_nn.ArucoDetectorYN.create(*models, [d5, d4])
        # setDictionaries must work even if the original ONNX file is gone.
        image = np.full((400, 600), 255, dtype=np.uint8)
        image[100:240, 100:240] = cv.aruco.generateImageMarker(d4, 7, 140)
        corners, ids, _, indices = detector.detectMarkersMultiDict(image)
        self.assertEqual(ids.ravel().tolist(), [7])
        self.assertEqual(indices.ravel().tolist(), [1])
        self.assertEqual(corners[0].shape, (1, 4, 2))
        detector.setDictionaries([d4])
        self.assertEqual(detector.getDictionaries()[0].markerSize, 4)
        self.assertEqual(detector.detectMarkers(image)[1].ravel().tolist(), [7])

    def test_dictionary_snapshot(self):
        book = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        row = book.bytesList[7:8].copy()
        custom = cv.aruco.Dictionary(row, 4, 0)
        detector = cv.aruco_nn.ArucoDetectorYN.create(*self.model_paths(), custom)
        image = np.full((400, 600), 255, np.uint8)

        def ids(i):
            image[68:260, 96:288] = cv.aruco.generateImageMarker(book, i, 192)
            result = detector.detectMarkers(image)[1]
            return [] if result is None else result.ravel().tolist()

        row[:] = book.bytesList[8:9]
        detector.getDictionaries()[0].bytesList[:] = book.bytesList[9:10]
        self.assertEqual(ids(7), [0])
        self.assertEqual(ids(8), [])
        self.assertEqual(ids(9), [])
        detector.setDictionaries([cv.aruco.Dictionary(row, 4, 0)])
        self.assertEqual(ids(7), [])
        self.assertEqual(ids(8), [0])

    def test_ratio_dictionary_indices(self):
        d4 = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
        image = np.full((400, 600), 255, np.uint8)
        image[68:260, 96:288] = cv.aruco.generateImageMarker(d4, 7, 192)
        bits = d4.getMarkerBits(7).astype(np.uint8)
        rows = [cv.aruco.Dictionary.getRatioListFromCellRatios(r)
                for r in (50 + 50 * bits, 100 * bits)]
        ratio = cv.aruco.Dictionary(np.vstack(rows), 4, 0, cv.aruco.DICT_ENCODING_CELL_RATIO)
        detector = cv.aruco_nn.ArucoDetectorYN.create(*self.model_paths(), ratio)
        self.assertEqual(detector.detectMarkers(image)[1].ravel().tolist(), [1])
        only_half = cv.aruco.Dictionary(rows[0], 4, 0, cv.aruco.DICT_ENCODING_CELL_RATIO)
        detector.setDictionaries([only_half, d4])
        self.assertEqual(len(detector.detectMarkers(image)[0]), 0)
        corners, ids, _, indices = detector.detectMarkersMultiDict(image)
        self.assertEqual(len(corners), 1)
        self.assertEqual(ids.ravel().tolist(), [7])
        self.assertEqual(indices.ravel().tolist(), [1])
        params = detector.getParams()
        params.classicRefine = False
        detector.setParams(params)
        with self.assertRaises(cv.error):
            detector.detectMarkersMultiDict(image)
        detector.setDictionaries([d4])
        self.assertEqual(detector.detectMarkers(image)[1].ravel().tolist(), [7])

    def test_custom_binary_correction_limit(self):
        base = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_6X6_1000)
        tag = cv.aruco.generateImageMarker(base, 7, 8)
        tag[1, 1] ^= 255
        image = np.full((400, 600), 255, np.uint8)
        image[68:260, 96:288] = tag.repeat(24, 0).repeat(24, 1)
        p = cv.aruco_nn.ArucoNNParams()
        p.classicRefine = False
        words = base.bytesList[7:8].copy()
        detector = cv.aruco_nn.ArucoDetectorYN.create(*self.model_paths(), cv.aruco.Dictionary(words, 6, 0), p)
        self.assertEqual(len(detector.detectMarkers(image)[0]), 0)
        detector.setDictionaries([cv.aruco.Dictionary(words, 6, 1)])
        self.assertEqual(detector.detectMarkers(image)[1].ravel().tolist(), [0])


if __name__ == '__main__':
    NewOpenCVTests.bootstrap()
