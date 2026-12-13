add_executable(nnet-mnist
    mnist-test.cpp
)

target_compile_features(nnet-mnist PRIVATE cxx_std_20)
target_compile_options(nnet-mnist PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
)
target_link_libraries(nnet-mnist PRIVATE nnet::nnet)

install(TARGETS nnet-mnist
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
