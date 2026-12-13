{
  description = "NNet: Modular C++20 neural network library";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-26.05";
    flake-utils.url = "github:numtide/flake-utils";
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      flake-utils,
      treefmt-nix,
    }:
    flake-utils.lib.eachSystem [ "x86_64-linux" "aarch64-darwin" ] (
      system:
      let
        pkgs = import nixpkgs { inherit system; };
        cppStdenv = pkgs.clangStdenv;

        treefmtEval = treefmt-nix.lib.evalModule pkgs {
          projectRootFile = "flake.nix";
          programs.clang-format.enable = true;
          programs.nixfmt.enable = true;
          settings.formatter.clang-format.includes = [
            "*.cpp"
            "*.hpp"
          ];
          settings.global.excludes = [
            "docs/**"
            "result/**"
            "build/**"
          ];
        };

        nnetPkg = pkgs.callPackage ./package.nix {
          stdenv = cppStdenv;
        };
      in
      {
        packages.default = nnetPkg;

        checks = {
          build-and-test = nnetPkg;
          formatting = treefmtEval.config.build.check self;
        };

        devShells.default = (pkgs.mkShell.override { stdenv = cppStdenv; }) {
          inputsFrom = [ nnetPkg ];
          packages =
            with pkgs;
            [
              cmake
              pkg-config
              clang-tools
            ]
            ++ pkgs.lib.optionals pkgs.stdenv.isLinux [
              gdb
            ];
          shellHook = ''
            echo "NNet C++20 dev shell (clang). Configure and test with:"
            echo "  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release"
            echo "  cmake --build build -j"
            echo "  ctest --test-dir build --output-on-failure"
          '';
        };

        formatter = treefmtEval.config.build.wrapper;
      }
    );
}
