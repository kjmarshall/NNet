add_executable(nnet-siren
    siren-test.cpp
)

target_compile_features(nnet-siren PRIVATE cxx_std_20)
target_compile_options(nnet-siren PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
)
target_link_libraries(nnet-siren PRIVATE nnet::nnet)

install(TARGETS nnet-siren
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
