$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path "build" | Out-Null

g++ -std=c++17 -O3 -Wall -Wextra -Iinclude `
    src/distance.cpp `
    src/vector_store.cpp `
    src/brute_force.cpp `
    tests/test_exact.cpp `
    -o build/test_exact.exe

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Built build/test_exact.exe"
