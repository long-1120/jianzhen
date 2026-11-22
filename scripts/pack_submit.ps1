<#
.SYNOPSIS
    打包提交用的源码压缩包，自动排除 .git、数据集、模型权重与构建产物。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\pack_submit.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\pack_submit.ps1 -Name "01_鉴真_团队名称.zip"
#>
param(
    [string]$Source = (Split-Path -Parent $PSScriptRoot),
    [string]$OutDir = (Join-Path (Split-Path -Parent $PSScriptRoot) "dist"),
    [string]$Name = "jianzhen-src.zip"
)

$ErrorActionPreference = "Stop"

# 必须排除的目录：版本库、虚拟环境、缓存、构建产物
$excludeDirNames = @(".git", ".venv", "venv", "__pycache__", "out", "dist", ".idea", "node_modules", "vendor")
# 数据与权重目录单独列出，避免误打成整包
$excludeDataDirs = @("ai\data", "ai\models")
# 必须排除的文件类型
$excludeFiles = @("*.npz", "*.npy", "*.pt", "*.pth", "*.onnx", "*.joblib", "*.zip")

$Source = (Resolve-Path $Source).Path
if (-not (Test-Path $Source)) { throw "源码目录不存在：$Source" }

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$zipPath = Join-Path $OutDir $Name
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("jianzhen-pack-" + [guid]::NewGuid().ToString("N"))

Write-Host "源目录：$Source"
Write-Host "临时目录：$tmp"

try {
    New-Item -ItemType Directory -Force -Path $tmp | Out-Null

    $robocopyArgs = @($Source, $tmp, "/E", "/NFL", "/NDL", "/NJH", "/NJS", "/NP")
    foreach ($d in $excludeDirNames) {
        $robocopyArgs += @("/XD", (Join-Path $Source $d))
    }
    foreach ($d in $excludeDataDirs) {
        $robocopyArgs += @("/XD", (Join-Path $Source $d))
    }
    $robocopyArgs += @("/XF")
    $robocopyArgs += $excludeFiles

    & robocopy @robocopyArgs | Out-Null
    # robocopy 约定：0~7 为成功，8 及以上才是失败
    if ($LASTEXITCODE -ge 8) {
        throw "robocopy 失败，退出码 $LASTEXITCODE"
    }

    if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
    Compress-Archive -Path (Join-Path $tmp "*") -DestinationPath $zipPath -Force

    # 校验：确认敏感目录没有被带进压缩包
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $archive = [System.IO.Compression.ZipFile]::OpenRead($zipPath)
    try {
        $bad = $archive.Entries | Where-Object {
            $_.FullName -like ".git/*" -or
            $_.FullName -like "ai/data/*" -or
            $_.FullName -like "ai/models/*" -or
            $_.FullName -like "*/.venv/*" -or
            $_.FullName -like "*/target/*"
        }
        if ($bad) {
            Write-Host ""
            Write-Warning "压缩包中仍包含以下不应提交的路径，请检查："
            $bad | ForEach-Object { Write-Host ("  " + $_.FullName) }
        } else {
            Write-Host "[检查] 未发现 .git、数据、权重、构建产物，符合提交要求。"
        }
        Write-Host ("[检查] 压缩包内共 {0} 个文件。" -f $archive.Entries.Count)
    } finally {
        $archive.Dispose()
    }

    $sizeMB = [math]::Round((Get-Item $zipPath).Length / 1MB, 2)
    Write-Host ""
    Write-Host "打包完成：$zipPath"
    Write-Host "文件大小：$sizeMB MB"
    Write-Host ""
    Write-Host "提交前再确认两件事："
    Write-Host "  1. 解压后不应出现 .git 目录"
    Write-Host "  2. 文件名按通知要求命名（赛题序号 + 赛题名称 + 团队名称）"
}
finally {
    if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue }
}
