# Upload, list, download, check and remove a small dataset with the cyxcloud CLI.
#
# Usage:  $env:CYXCLOUD_SERVER = 'https://cloud.example.com'; .\cli_walk.ps1
#
# Needs: cyxcloud on PATH (or $env:CYXCLOUD = 'path\to\cyxcloud.exe'), Python,
# and a CyxCloud with at least one storage node online. If you are not signed
# in, `cyxcloud login` asks for your email and password.
$ErrorActionPreference = 'Stop'

$cyxcloud = if ($env:CYXCLOUD) { $env:CYXCLOUD } else { 'cyxcloud' }
$python = if (Get-Command python -ErrorAction SilentlyContinue) { 'python' } else { 'py' }
$name = "cyxcloud-example-$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())"
$work = Join-Path ([IO.Path]::GetTempPath()) $name

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe $($Arguments -join ' ') failed with exit code $LASTEXITCODE" }
}

try {
    # 1. Sign in, unless already signed in.
    & $cyxcloud whoami *> $null
    if ($LASTEXITCODE -ne 0) {
        if ($env:CYXCLOUD_SERVER) {
            Invoke-Checked $cyxcloud @('login', '--server', $env:CYXCLOUD_SERVER)
        } else {
            Invoke-Checked $cyxcloud @('login')
        }
    }
    Invoke-Checked $cyxcloud @('whoami')

    # 2. Make the mock files.
    $upload = Join-Path $work 'upload'
    $download = Join-Path $work 'download'
    Invoke-Checked $python @((Join-Path $PSScriptRoot 'make_sample_files.py'), $upload)

    # 3. Upload them as one dataset.
    Invoke-Checked $cyxcloud @('dataset', 'put', $upload, '--name', $name, '--description', 'CyxCloud example (mock data)')

    # 4. List and show it.
    Invoke-Checked $cyxcloud @('dataset', 'ls', '--filter', $name)
    Invoke-Checked $cyxcloud @('dataset', 'info', $name)

    # 5. Download it (each file is SHA-256 checked by the CLI) and compare.
    Invoke-Checked $cyxcloud @('dataset', 'get', $name, '-o', $download)
    foreach ($file in Get-ChildItem -File $upload) {
        $sent = (Get-FileHash $file.FullName -Algorithm SHA256).Hash
        $back = (Get-FileHash (Join-Path $download $file.Name) -Algorithm SHA256).Hash
        if ($sent -ne $back) { throw "$($file.Name) came back different" }
    }
    Write-Output 'round trip ok: the downloaded files match the uploaded ones'

    # 6. Remove the dataset.
    Invoke-Checked $cyxcloud @('dataset', 'rm', $name, '--force')
}
finally {
    if (Test-Path $work) { Remove-Item -Recurse -Force $work }
}
