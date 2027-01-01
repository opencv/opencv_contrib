// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#ifndef OPENCV_ARUCO_NN_JAVA_CONVERTERS_HPP
#define OPENCV_ARUCO_NN_JAVA_CONVERTERS_HPP

#include <jni.h>
#include "opencv_java.hpp"
#include "opencv2/aruco_nn.hpp"

namespace aruco_nn_java {

// A throwing List implementation must not leave an exception pending when
// the generated JNI wrapper translates the conversion error to CvException.
inline void checkCall(JNIEnv* env)
{
    if (env->ExceptionCheck()) {
        env->ExceptionClear();
        CV_Error(cv::Error::StsBadArg, "Java ArUco argument conversion failed");
    }
}

// Both objdetect wrappers own a value, not a Ptr<T>. Construct returned
// objects in Java so that their normal native cleanup remains in charge.
template<class T> T& value(JNIEnv* env, jclass type, jobject obj)
{
    CV_Assert(obj && env->IsInstanceOf(obj, type));
    const jlong address = GETNATIVEOBJ(env, type, obj);
    CV_Assert(address);
    return *reinterpret_cast<T*>(address);
}

template<class T> jobject wrap(JNIEnv* env, jclass type, const T& src)
{
    jobject obj = env->NewObject(type, env->GetMethodID(type, "<init>", "()V"));
    checkCall(env);
    value<T>(env, type, obj) = src;
    return obj;
}

} // namespace aruco_nn_java

static inline cv::aruco::DetectorParameters arucoNNParams(JNIEnv* env, jobject obj)
{
    jclass type = env->FindClass("org/opencv/objdetect/DetectorParameters");
    return aruco_nn_java::value<cv::aruco::DetectorParameters>(env, type, obj);
}

static inline jobject arucoNNParams(JNIEnv* env, const cv::aruco::DetectorParameters& params)
{
    jclass type = env->FindClass("org/opencv/objdetect/DetectorParameters");
    return aruco_nn_java::wrap(env, type, params);
}

static inline std::vector<cv::aruco::Dictionary> List_to_vector_aruco_Dictionary(JNIEnv* env, jobject list)
{
    CV_Assert(list);
    jclass cls = env->FindClass("java/util/List");
    jclass type = env->FindClass("org/opencv/objdetect/Dictionary");
    const jmethodID get = LIST_GET(env, cls);
    const jint size = env->CallIntMethod(list, LIST_SIZE(env, cls));
    aruco_nn_java::checkCall(env);
    std::vector<cv::aruco::Dictionary> result;
    for (jint i = 0; i < size; ++i) {
        jobject obj = env->CallObjectMethod(list, get, i);
        aruco_nn_java::checkCall(env);
        result.push_back(aruco_nn_java::value<cv::aruco::Dictionary>(env, type, obj));
        env->DeleteLocalRef(obj);
    }
    return result;
}

static inline jobject vector_aruco_Dictionary_to_List(JNIEnv* env, const std::vector<cv::aruco::Dictionary>& dicts)
{
    jclass cls = env->FindClass("java/util/ArrayList");
    jclass type = env->FindClass("org/opencv/objdetect/Dictionary");
    const jmethodID add = LIST_ADD(env, cls);
    jobject result = env->NewObject(cls, CONSTRUCTOR(env, cls), static_cast<jint>(dicts.size()));
    aruco_nn_java::checkCall(env);
    for (const auto& d : dicts) {
        jobject obj = aruco_nn_java::wrap(env, type, d);
        env->CallBooleanMethod(result, add, obj);
        aruco_nn_java::checkCall(env);
        env->DeleteLocalRef(obj);
    }
    return result;
}

#endif
