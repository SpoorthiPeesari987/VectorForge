$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path "build" | Out-Null

Write-Host "Building build/test_exact.exe..."
g++ -std=c++17 -O3 -Wall -Wextra -Iinclude `
    src/distance.cpp `
    src/vector_store.cpp `
    src/brute_force.cpp `
    tests/test_exact.cpp `
    -o build/test_exact.exe

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Building build/test_ivf.exe..."
g++ -std=c++17 -O3 -Wall -Wextra -Iinclude `
    src/distance.cpp `
    src/vector_store.cpp `
    src/brute_force.cpp `
    src/kmeans.cpp `
    src/ivf_index.cpp `
    tests/test_ivf.cpp `
    -o build/test_ivf.exe

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Building build/test_hnsw.exe..."
g++ -std=c++17 -O3 -Wall -Wextra -Iinclude `
    src/distance.cpp `
    src/vector_store.cpp `
    src/brute_force.cpp `
    src/kmeans.cpp `
    src/ivf_index.cpp `
    src/hnsw_index.cpp `
    tests/test_hnsw.cpp `
    -o build/test_hnsw.exe

if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Running build/test_exact.exe..."
.\build\test_exact.exe
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Running build/test_ivf.exe..."
.\build\test_ivf.exe
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Running build/test_hnsw.exe..."
.\build\test_hnsw.exe
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
