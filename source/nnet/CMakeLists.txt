add_library(nnet STATIC
    serialization/safetensors.cpp
)
add_library(nnet::nnet ALIAS nnet)

target_compile_features(nnet PUBLIC cxx_std_20)
target_compile_options(nnet PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
)
target_include_directories(nnet PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source/nnet>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/nnet>
)
target_link_libraries(nnet PUBLIC
    nnet::utils
    Eigen3::Eigen
    nlohmann_json::nlohmann_json
)

install(TARGETS nnet
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/nnet
    FILES_MATCHING PATTERN "*.hpp"
)
