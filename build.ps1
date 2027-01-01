$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path "build" | Out-Null

$coreSources = @(
    "src/distance.cpp",
    "src/vector_store.cpp",
    "src/brute_force.cpp",
    "src/kmeans.cpp",
    "src/ivf_index.cpp",
    "src/hnsw_index.cpp",
    "src/batch_search.cpp"
)

Write-Host "Building build/test_exact.exe..."
g++ -std=c++17 -O3 -Wall -Wextra -Iinclude `
    src/distance.cpp `
    src/vector_store.cpp `
    src/brute_force.cpp `
    tests/test_exact.cpp `
    -o build/test_exact.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Building build/test_ivf.exe..."
g++ -std=c++17 -O3 -Wall -Wextra -Iinclude `
    src/distance.cpp `
    src/vector_store.cpp `
    src/brute_force.cpp `
    src/kmeans.cpp `
    src/ivf_index.cpp `
    tests/test_ivf.cpp `
    -o build/test_ivf.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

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
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Building build/test_persistence.exe..."
g++ -std=c++17 -O3 -Wall -Wextra -Iinclude @coreSources tests/test_persistence.cpp -o build/test_persistence.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Building build/vectorforge.exe..."
g++ -std=c++17 -O3 -Wall -Wextra -Iinclude @coreSources src/main.cpp -o build/vectorforge.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Running build/test_exact.exe..."
.\build\test_exact.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Running build/test_ivf.exe..."
.\build\test_ivf.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Running build/test_hnsw.exe..."
.\build\test_hnsw.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Running build/test_persistence.exe..."
.\build\test_persistence.exe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Running CLI smoke test (vectorforge.exe --help)..."
.\build\vectorforge.exe --help
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
