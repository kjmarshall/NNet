if(NNET_BUILD_TESTS)
    add_subdirectory(gtest)
endif()

if(NNET_BUILD_EXAMPLES)
    add_subdirectory(regression)
    add_subdirectory(mnist)
    add_subdirectory(siren)
endif()
