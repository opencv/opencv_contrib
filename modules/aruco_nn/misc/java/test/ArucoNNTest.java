// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

package org.opencv.test.aruco_nn;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.opencv.aruco_nn.ArucoDetectorYN;
import org.opencv.aruco_nn.ArucoNNParams;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.objdetect.DetectorParameters;
import org.opencv.objdetect.Dictionary;
import org.opencv.objdetect.Objdetect;
import org.opencv.test.OpenCVTestCase;

public class ArucoNNTest extends OpenCVTestCase {
    public void testDetectorParameters() {
        ArucoNNParams params = new ArucoNNParams();
        assertFalse(params.get_recoverSmallMarkers());
        DetectorParameters classic = params.get_detectorParams();
        classic.set_markerBorderBits(2);
        assertEquals(1, params.get_detectorParams().get_markerBorderBits());
        params.set_detectorParams(classic);
        classic.set_markerBorderBits(3);
        assertEquals(2, params.get_detectorParams().get_markerBorderBits());
    }

    public void testDictionaryOrder() {
        String root = System.getenv("OPENCV_TEST_DATA_PATH");
        if (root == null) return;
        String path = root + "/cv/dnn/onnx/models/";
        String detector = path + "aruco_yunet_w32.onnx";
        String corner = path + "aruco_corner_hm_int8.onnx";
        String decoder = path + "aruco_decoder_md64.onnx";
        if (!new File(detector).isFile() || !new File(corner).isFile() || !new File(decoder).isFile()) return;

        Dictionary d4 = Objdetect.getPredefinedDictionary(Objdetect.DICT_4X4_50);
        Dictionary d6 = Objdetect.getPredefinedDictionary(Objdetect.DICT_6X6_50);
        List<Dictionary> dictionaries = Arrays.asList(d6, d4);
        ArucoDetectorYN single = ArucoDetectorYN.create(detector, corner, decoder, d4);
        assertEquals(1, single.getDictionaries().size());
        single.setDictionaries(dictionaries);
        assertEquals(6, single.getDictionaries().get(0).get_markerSize());
        assertEquals(4, single.getDictionaries().get(1).get_markerSize());

        ArucoDetectorYN multi = ArucoDetectorYN.create(detector, corner, decoder, dictionaries, new ArucoNNParams());
        Mat image = new Mat(400, 600, CvType.CV_8UC1, Scalar.all(255));
        Mat marker = new Mat();
        d4.generateImageMarker(7, 144, marker);
        marker.copyTo(image.submat(100, 244, 100, 244));
        List<Mat> corners = new ArrayList<Mat>();
        Mat ids = new Mat(), indices = new Mat();
        multi.detectMarkersMultiDict(image, corners, ids, new ArrayList<Mat>(), indices);
        assertEquals(1, corners.size());
        assertEquals(7, (int) ids.get(0, 0)[0]);
        assertEquals(1, (int) indices.get(0, 0)[0]);

        Mat data = d4.get_bytesList().row(7).clone();
        single.setDictionaries(Arrays.asList(new Dictionary(data, 4, 0)));
        double first = data.get(0, 0)[0];
        data.setTo(Scalar.all(first + 1));
        Mat copy = single.getDictionaries().get(0).get_bytesList();
        assertEquals(first, copy.get(0, 0)[0], 0.0);
        copy.setTo(Scalar.all(first + 2));
        assertEquals(first, single.getDictionaries().get(0).get_bytesList().get(0, 0)[0], 0.0);

        DetectorParameters classic = multi.getDetectorParameters();
        classic.set_markerBorderBits(2);
        multi.setDetectorParameters(classic);
        assertEquals(2, multi.getParams().get_detectorParams().get_markerBorderBits());
    }
}
