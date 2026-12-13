add_executable(nnet-regression
    regression-test.cpp
)

target_compile_features(nnet-regression PRIVATE cxx_std_20)
target_compile_options(nnet-regression PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
)
target_link_libraries(nnet-regression PRIVATE nnet::nnet)

install(TARGETS nnet-regression
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
