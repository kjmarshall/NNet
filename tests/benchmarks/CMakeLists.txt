add_executable(nnet-tabular
    tabular-benchmark.cpp
)

target_compile_features(nnet-tabular PRIVATE cxx_std_20)
target_compile_options(nnet-tabular PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
)
target_link_libraries(nnet-tabular PRIVATE nnet::nnet)

install(TARGETS nnet-tabular
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
