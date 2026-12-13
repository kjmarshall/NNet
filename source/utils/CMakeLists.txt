add_library(nnet_utils STATIC
    progress-bar.cpp
)
add_library(nnet::utils ALIAS nnet_utils)

target_compile_features(nnet_utils PUBLIC cxx_std_20)
target_compile_options(nnet_utils PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
)
target_include_directories(nnet_utils PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/source>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(nnet_utils PUBLIC Eigen3::Eigen)

install(TARGETS nnet_utils
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/utils
    FILES_MATCHING PATTERN "*.hpp"
)
