set(the_description "Neural ArUco pipeline (YuNet proposals + neural corners/decoder + classicRefine)")
ocv_define_module(aruco_nn opencv_core opencv_geometry opencv_imgproc opencv_objdetect opencv_dnn
                  WRAP java objc python js)

option(OPENCV_ARUCO_NN_DOWNLOAD_MODELS "Download the three aruco_nn sample models" OFF)
if(NOT OPENCV_ARUCO_NN_DOWNLOAD_MODELS)
  return()
endif()

# Three models are downloaded like other contrib DNN models. Each URL can be
# overridden (cmake or env) with OPENCV_ARUCO_NN_<STAGE>_URL; tests use the
# copies shipped in opencv_extra test data.
set(aruco_nn_detector_model "aruco_yunet_w32.onnx")
set(aruco_nn_detector_md5 "9fcf873a37294a4feafeb8d1fbb8c10e")
set(aruco_nn_corner_model "aruco_corner_hm_int8.onnx")
set(aruco_nn_corner_md5 "eb31c3e29ee8873d3d17218c3200f846")
set(aruco_nn_decoder_model "aruco_decoder_md64.onnx")
set(aruco_nn_decoder_md5 "dfa0223ee9abfdb3514171cc23c51280")

set(aruco_nn_stages detector corner decoder)

# Pinned model URLs. Accept the original lowercase stage names as a fallback.
set(aruco_nn_detector_default_url "https://raw.githubusercontent.com/LiaoZiqi-GZFLS/aruco_nn_models/f6ff8cf2df325ac745a86694742f6116a0b50bf2/aruco_yunet_w32.onnx")
set(aruco_nn_corner_default_url "https://raw.githubusercontent.com/LiaoZiqi-GZFLS/aruco_nn_models/f6ff8cf2df325ac745a86694742f6116a0b50bf2/aruco_corner_hm_int8.onnx")
set(aruco_nn_decoder_default_url "https://raw.githubusercontent.com/LiaoZiqi-GZFLS/aruco_nn_models/f6ff8cf2df325ac745a86694742f6116a0b50bf2/aruco_decoder_md64.onnx")
foreach(stage ${aruco_nn_stages})
  string(TOUPPER "${stage}" _stage)
  set(_url "${OPENCV_ARUCO_NN_${_stage}_URL}")
  if(NOT _url)
    set(_url "$ENV{OPENCV_ARUCO_NN_${_stage}_URL}")
  endif()
  if(NOT _url)
    set(_url "${OPENCV_ARUCO_NN_${stage}_URL}")
  endif()
  if(NOT _url)
    set(_url "$ENV{OPENCV_ARUCO_NN_${stage}_URL}")
  endif()
  if(NOT _url)
    set(_url "${aruco_nn_${stage}_default_url}")
  endif()
  if(_url)
    ocv_download(FILENAME ${aruco_nn_${stage}_model}
                 HASH ${aruco_nn_${stage}_md5}
                 URL "${_url}"
                 DESTINATION_DIR "${CMAKE_BINARY_DIR}/downloads/aruco_nn"
                 ID "aruco_nn"
                 STATUS res)
    if(NOT res)
      message(WARNING "aruco_nn: cannot download ${aruco_nn_${stage}_model}")
    endif()
  else()
    message(STATUS "aruco_nn: OPENCV_ARUCO_NN_${stage}_URL is not set; "
                   "samples expect a local ${aruco_nn_${stage}_model}")
  endif()
endforeach()
