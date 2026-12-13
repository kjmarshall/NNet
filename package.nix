{
  lib,
  stdenv,
  cmake,
  eigen,
  nlohmann_json,
  gtest,
}:

stdenv.mkDerivation {
  pname = "nnet";
  version = "2.0.0";

  src = lib.cleanSourceWith {
    src = ./.;
    filter =
      path: _type:
      let
        rel = lib.removePrefix (toString ./. + "/") (toString path);
      in
      !(lib.hasPrefix "build" rel)
      && !(lib.hasPrefix "result" rel)
      && !(lib.hasPrefix "bin/" rel)
      && !(lib.hasPrefix "lib/" rel);
  };

  nativeBuildInputs = [ cmake ];

  buildInputs = [
    eigen
    nlohmann_json
    gtest
  ];

  cmakeFlags = [
    "-DCMAKE_BUILD_TYPE=Release"
    "-DNNET_BUILD_TESTS=ON"
    "-DNNET_BUILD_EXAMPLES=ON"
  ];

  doCheck = true;
  checkPhase = ''
    runHook preCheck
    ctest --output-on-failure
    runHook postCheck
  '';

  meta = {
    description = "Modular C++20 neural network library with Eigen and Safetensors checkpoints";
    license = lib.licenses.mit;
    platforms = [
      "x86_64-linux"
      "aarch64-darwin"
    ];
  };
}
