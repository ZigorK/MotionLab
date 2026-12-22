param([switch] $PackageOnly)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
function Invoke-CheckedProgram {
    param([string] $FilePath, [string[]] $Arguments)
    & $FilePath @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Ошибка $FilePath ($LASTEXITCODE)" }
}
function Get-MotionLabResource {
    param([string] $Url, [string] $Path, [string] $Hash)
    if (-not (Test-Path $Path)) { Invoke-WebRequest -Uri $Url -OutFile $Path }
    if ((Get-FileHash $Path -Algorithm SHA256).Hash -ne $Hash) { throw "Не совпала сумма $Path" }
}
New-Item -ItemType Directory -Force -Path build,dist | Out-Null
if (-not (Test-Path .venv\Scripts\python.exe)) {
    Invoke-CheckedProgram 'py' @('-3.12','-m','venv','.venv')
}
$python = '.venv\Scripts\python.exe'
Invoke-CheckedProgram $python @('-m','pip','install','-r','requirements.txt','pyinstaller==6.22.3')
Get-MotionLabResource 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task' 'pose.task' '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a'
Get-MotionLabResource 'https://upload.wikimedia.org/wikipedia/commons/f/f1/Jumping_Jacks-GcfADxQr0kI.webm' 'build\sample-source.webm' 'b0f95f3e281ed3f6ecd5294cc1d3dd5ed55d9606cda7a69d55195ee7187cb11b'
Get-MotionLabResource 'https://github.com/Genymobile/scrcpy/releases/download/v5.0.1/scrcpy-win64-v5.0.1.zip' 'build\scrcpy.zip' 'b12a2c4ee8be317422451fc7dcf8ee20a71b5ea7ef9ad73ddd825a25316227a5'
Invoke-CheckedProgram 'ffmpeg' @('-v','error','-y','-i','build\sample-source.webm','-ss','5','-t','6','-an','-map_metadata','-1','-vf','scale=1280:720','-c:v','libvpx-vp9','-b:v','0','-crf','28','-threads','4','-row-mt','1','-speed','4','sample.webm')
if (-not $PackageOnly) {
    Invoke-CheckedProgram $python @('-m','pytest','-q','-W','error','tests/test_calisthenics.py','tests/test_sport_motion.py','tests/test_sport_catalog.py','tests/test_sport_people.py','tests/test_sport_studio.py')
}
Invoke-CheckedProgram $python @('-m','PyInstaller','--noconfirm','--distpath','build/portable','packaging/MotionLab.spec')
Expand-Archive 'build\scrcpy.zip' 'build\windows-tools' -Force
$folder = 'build\portable\MotionLab'
Copy-Item -Recurse 'build\windows-tools\scrcpy-win64-v5.0.1' "$folder\_internal\tools"
Invoke-CheckedProgram $python @('packaging/notices.py')
Set-Content -Path "$folder\Lab.cmd" -Value '@start "" "%~dp0MotionLab.exe" --lab' -Encoding ascii
if (-not $PackageOnly) {
    $env:QT_QPA_PLATFORM = 'offscreen'
    $check = Start-Process -FilePath "$folder\MotionLab.exe" -ArgumentList '--check' -PassThru -Wait
    if ($check.ExitCode -ne 0) {throw 'Ошибка проверки собранного приложения'}
    Remove-Item Env:\QT_QPA_PLATFORM
}
Invoke-CheckedProgram $python @('-m','zipfile','-c','dist/MotionLab-Windows-x64.zip',$folder)
if (Get-Command ISCC.exe -ErrorAction SilentlyContinue) {
    Invoke-CheckedProgram 'ISCC.exe' @('packaging\MotionLab.iss')
}
