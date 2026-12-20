param([string]$Cache = "$PSScriptRoot\engine\cache")
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$items = Get-Content -Raw artifacts.json | ConvertFrom-Json
foreach($dir in @('engine','models','Input','Result','Logs',$Cache)){
    if(!(Test-Path -LiteralPath $dir)){New-Item -ItemType Directory -Path $dir | Out-Null}
}
function Confirm-Artifact($path,$row){
    if((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $row.sha256){throw "SHA256 mismatch: $path"}
}
foreach($a in $items){
    $file=Join-Path $Cache $a.name
    if($a.kind -eq 'model'){
        $dest=Join-Path 'models' $a.name
        if(Test-Path -LiteralPath $dest){Confirm-Artifact $dest $a; continue}
    }
    if(!(Test-Path -LiteralPath $file)){
        $part="$file.partial"
        curl.exe -fL --retry 3 $a.url -o $part
        if($LASTEXITCODE){throw "Download failed: $file"}
        Confirm-Artifact $part $a
        Move-Item -LiteralPath $part -Destination $file
    }
    Confirm-Artifact $file $a
    if($a.kind -eq 'model'){Copy-Item -LiteralPath $file -Destination $dest}
}
foreach($kind in 'python','flux','vision'){
    $dest="engine\$kind"
    if(Test-Path "$dest\.restored"){continue}
    if(Test-Path $dest){throw "Existing environment at $dest. Restore in a clean folder."}
    foreach($a in $items | Where-Object kind -eq $kind){
        Expand-Archive -LiteralPath (Join-Path $Cache $a.name) -DestinationPath $dest
    }
    if($kind -eq 'python'){
        Add-Content "$dest\python312._pth" 'import site' -Encoding ascii
        $pip=Join-Path $Cache ($items | Where-Object name -like 'pip-*.whl').name
        & "$dest\python.exe" -c "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')" $pip install --no-index --no-deps --no-cache-dir --no-warn-script-location --ignore-installed --find-links $Cache -r requirements.txt
        if($LASTEXITCODE){throw 'Python install failed'}
    }
    New-Item -ItemType File -Path "$dest\.restored" | Out-Null
}
& engine\python\python.exe -m pip check
if($LASTEXITCODE){throw 'Dependency check failed'}
& engine\python\python.exe -c "import cv2,numpy,PIL,onnxruntime"
if($LASTEXITCODE){throw 'Import check failed'}
Write-Host 'Ready. Open Start.cmd.'

