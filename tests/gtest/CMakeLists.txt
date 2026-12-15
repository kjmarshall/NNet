add_executable(nnet-tests
    test_activations.cpp
    test_autograd.cpp
    test_data_handlers.cpp
    test_evaluation_and_early_stopping.cpp
    test_layers_and_init.cpp
    test_losses.cpp
    test_norm_dropout_residual.cpp
    test_optimizers.cpp
    test_safetensors.cpp
    test_schedulers_and_clipping.cpp
    test_tensor.cpp
    test_tensor_ops_and_einsum.cpp
    test_training_and_convergence.cpp
)

target_compile_features(nnet-tests PRIVATE cxx_std_20)
target_compile_options(nnet-tests PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>
)
target_link_libraries(nnet-tests PRIVATE
    nnet::nnet
    GTest::gtest_main
)

gtest_discover_tests(nnet-tests)
