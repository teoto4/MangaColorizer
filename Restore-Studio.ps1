# Optional local research runtime. Requires the original Restore.ps1 environment.
param([switch]$VerifyOnly,[switch]$Atelier,[switch]$MossRef,[switch]$Pose,[switch]$Role)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$runtime = Join-Path $PSScriptRoot 'engine/studio_runtime'
$py = Join-Path $runtime 'py/python.exe'
if (!(Test-Path 'engine/python/python.exe')) { throw 'Run Restore.ps1 first.' }
if (!(Test-Path -LiteralPath $py)) {
    if ($VerifyOnly) { throw 'Studio environment not found.' }
    if ((Get-PSDrive -Name (Get-Item $PSScriptRoot).PSDrive.Name).Free -lt 23GB) { throw 'Need 23 GiB free for setup.' }
    $pythonHome = Join-Path $runtime 'py'
    $packages = Join-Path $pythonHome 'Lib/site-packages'
    New-Item $packages -ItemType Directory -Force | Out-Null
    Get-ChildItem 'engine/python' -File | Copy-Item -Destination $pythonHome
    Get-ChildItem 'engine/python/Lib/site-packages/pip*' | Copy-Item -Destination $packages -Recurse
}
$repos = @(
    @('comfy','https://github.com/Comfy-Org/ComfyUI.git','42fcf290e59d10fc02f0ffeda9a2be8232402b88'),
    @('ref','https://github.com/ArcAnima/ComfyUI-Anima-Ref-Adapter.git','f02d54dd34593b4d4ce27b38de2a996049aeac58'),
    @('snap','https://github.com/ArcAnima/SnapRef.git','62cdcf7be96cfbe7ffc608f85f8cf990bb89e17e')
)
foreach ($spec in $repos) {
    $target = Join-Path $runtime $spec[0]
    if (!(Test-Path -LiteralPath $target)) {
        if ($VerifyOnly) { throw "Missing $target" }
        git init -q $target
        if ($LASTEXITCODE) { throw "Cannot create $target" }
        git -C $target fetch --depth=1 $spec[1] $spec[2]
        if ($LASTEXITCODE) { throw "Cannot fetch $target" }
        git -C $target checkout --detach FETCH_HEAD
        if ($LASTEXITCODE) { throw "Cannot check out $target" }
    }
    if ((git -C $target rev-parse HEAD) -ne $spec[2]) { throw "Unexpected source revision at $target" }
}
$requirements = Get-Content 'studio-requirements.txt'
if (!$VerifyOnly) {
    $gpu = $requirements | Where-Object { $_ -match '^(torch|torchvision)==' }
    $other = $requirements | Where-Object { $_ -and $_ -notmatch '^(torch|torchvision)==' }
    & $py -m pip install --no-cache-dir --only-binary=:all: --no-deps --index-url https://download.pytorch.org/whl/cu130 @gpu
    if ($LASTEXITCODE) { throw 'PyTorch installation failed.' }
    & $py -m pip install --no-cache-dir --only-binary=:all: --no-deps @other
    if ($LASTEXITCODE) { throw 'Studio packages failed.' }
}
$installed = & $py -m pip freeze
if ($LASTEXITCODE -or (Compare-Object $requirements $installed)) { throw 'Check studio-requirements.txt' }
& $py -m pip check
if ($LASTEXITCODE) { throw 'Missing dependencies.' }
$face = Join-Path $runtime 'face'
if (!$VerifyOnly -and !(Test-Path -LiteralPath "$face/anime_face_detector")) {
    & $py -m pip install --no-cache-dir --no-deps --only-binary=:all: --target $face --require-hashes -r studio-face.txt
    if ($LASTEXITCODE) { throw 'Studio landmarks installation failed.' }
}
& $py -X utf8 engine/studio_landmarks.py --verify
if ($LASTEXITCODE) { throw 'Check isolated Studio landmarks runtime.' }
$weights = @(Get-Content 'studio-weights.json' -Raw | ConvertFrom-Json)
if ($Atelier) {
    $weights += @(Get-Content 'Config/atelier-weights.json' -Raw | ConvertFrom-Json)
}
if ($MossRef) {
    $snapshot = Get-Content 'Config/atelier-moss.json' -Raw | ConvertFrom-Json
    $weights += @($snapshot.adapter)
}
if ($Pose) {
    $poseSnapshot = Get-Content 'Config/atelier-pose.json' -Raw | ConvertFrom-Json
    $weights += @($poseSnapshot.adapter)
}
foreach ($row in $weights) {
    $dest = Join-Path "$runtime/comfy/models" $row.path
    if (!(Test-Path -LiteralPath $dest)) {
        if ($VerifyOnly) { throw "Missing $dest" }
        New-Item -ItemType Directory -Force -Path (Split-Path $dest -Parent) | Out-Null
        $partial = "$dest.partial"
        curl.exe --retry 4 -fLsS -C - -o $partial $row.url
        if ($LASTEXITCODE -or (Get-FileHash $partial).Hash -ne $row.sha256) { throw "Download or digest failed: $dest" }
        Rename-Item -LiteralPath $partial -NewName (Split-Path $dest -Leaf)
    } elseif ((Get-FileHash $dest).Hash -ne $row.sha256) { throw "Unexpected model digest at $dest" }
}
if ($Role) {
    $options = @()
    if ($VerifyOnly) { $options += '--verify-only' }
    & 'engine/python/python.exe' -X utf8 tools/restore_role.py @options
    if ($LASTEXITCODE) { throw 'Check Role Ref files.' }
}
Write-Output 'Studio verified.'
