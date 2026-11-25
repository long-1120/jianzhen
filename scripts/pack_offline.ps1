<#
.SYNOPSIS
    在有网络的机器上下载 Python 与 Maven 依赖，供现场无网络时离线安装。

.DESCRIPTION
    Python 依赖下载到 vendor\py，Maven 依赖下载到 vendor\m2。
    必须在与演示机器相同的操作系统与架构上执行（本项目为 Windows x64）。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\pack_offline.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\pack_offline.ps1 -CpuOnly -SkipMaven
#>
param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [switch]$CpuOnly,
    [switch]$SkipMaven,
    [string]$PipIndex = "https://mirrors.aliyun.com/pypi/simple/"
)

$ErrorActionPreference = "Stop"

$Root = (Resolve-Path $Root).Path
$vendor = Join-Path $Root "vendor"
$pyDir = Join-Path $vendor "py"
$m2Dir = Join-Path $vendor "m2"
$req = Join-Path $Root "ai\requirements.txt"

New-Item -ItemType Directory -Force -Path $pyDir | Out-Null

Write-Host "项目根目录：$Root"
Write-Host "Python 依赖目录：$pyDir"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "未找到 python 命令，请先安装 Python 3.10+ 并加入 PATH"
}
if (-not (Test-Path $req)) {
    throw "未找到依赖清单：$req"
}

# 1) PyTorch：Windows 默认从 PyPI 取的是 CPU 版本，体积仍然较大
if ($CpuOnly) {
    Write-Host ""
    Write-Host "[1/3] 从 PyTorch 官方 CPU 源下载 torch / torchvision ..."
    & python -m pip download torch torchvision -d $pyDir --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "PyTorch CPU 版本下载失败" }

    Write-Host ""
    Write-Host "[2/3] 下载其余 Python 依赖 ..."
    $others = Join-Path $vendor "requirements-no-torch.txt"
    Get-Content $req | Where-Object {
        $_ -notmatch '^\s*#' -and $_ -notmatch '^\s*$' -and $_ -notmatch '^torch' -and $_ -notmatch '^torchvision'
    } | Set-Content -Path $others -Encoding UTF8
    & python -m pip download -r $others -d $pyDir -i $PipIndex
    if ($LASTEXITCODE -ne 0) { throw "Python 依赖下载失败" }
    Remove-Item $others -Force
} else {
    Write-Host ""
    Write-Host "下载全部 Python 依赖（含 PyTorch）..."
    & python -m pip download -r $req -d $pyDir -i $PipIndex
    if ($LASTEXITCODE -ne 0) { throw "Python 依赖下载失败" }
}

# 2) 预训练权重：现场断网时 torchvision 无法从 download.pytorch.org 拉取
$torchDir = Join-Path $vendor "torch_cache"
New-Item -ItemType Directory -Force -Path $torchDir | Out-Null
$pyExe = Join-Path $Root "ai\.venv\Scripts\python.exe"
if (-not (Test-Path $pyExe)) { $pyExe = "python" }

Write-Host ""
Write-Host "[3/3] 预下载 ResNet50 预训练权重到 $torchDir ..."
$env:TORCH_HOME = $torchDir
& $pyExe -c "import torchvision.models as m; m.resnet50(weights=m.ResNet50_Weights.IMAGENET1K_V2); print('resnet50 权重就绪')"
if ($LASTEXITCODE -ne 0) {
    Write-Warning "权重预下载失败。请确认所用 Python 已安装 torchvision，或手动把 resnet50-*.pth 放到 vendor\torch_cache\hub\checkpoints\"
}

# 3) Maven 依赖
if (-not $SkipMaven) {
    if (-not (Get-Command mvn -ErrorAction SilentlyContinue)) {
        Write-Warning "未找到 mvn 命令，跳过 Maven 依赖下载。安装 Maven 后重跑，或加上 -SkipMaven 明确跳过。"
    } else {
        Write-Host ""
        Write-Host "下载 Maven 依赖到 $m2Dir ..."
        New-Item -ItemType Directory -Force -Path $m2Dir | Out-Null
        & mvn -B -f (Join-Path $Root "web\pom.xml") "-Dmaven.repo.local=$m2Dir" dependency:go-offline
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Maven 依赖下载未完全成功，可稍后重跑一次；go-offline 偶尔会漏掉插件。"
        }

        # go-offline 只解析声明过的依赖与插件，对只在打包阶段才用到的 artifact 会漏下载
        # （实测漏过 slf4j-api-2.0.13.jar、byte-buddy(-agent)-1.14.13.jar，只有 pom 没有 jar）。
        # 补一次真实构建，确保 vendor\m2 完整、现场 mvn -o 可用。
        Write-Host ""
        Write-Host "试构建一次以补全 go-offline 漏掉的依赖 ..."
        & mvn -B -f (Join-Path $Root "web\pom.xml") "-Dmaven.repo.local=$m2Dir" -DskipTests package
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Maven 试构建失败，离线包可能仍不完整，请检查 vendor\m2 后重跑。"
        }
    }
}

$pyCount = (Get-ChildItem $pyDir -File -ErrorAction SilentlyContinue | Measure-Object).Count
$pySizeMB = [math]::Round(((Get-ChildItem $pyDir -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1MB), 1)

Write-Host ""
$torchFiles = Get-ChildItem $torchDir -Recurse -File -Filter "*.pth" -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "离线依赖准备完成"
Write-Host ("  Python 包：{0} 个，合计约 {1} MB" -f $pyCount, $pySizeMB)
Write-Host ("  模型权重：{0} 个 .pth" -f ($torchFiles | Measure-Object).Count)
Write-Host ("  存放位置：{0}" -f $vendor)
Write-Host ""
Write-Host "【无网络机器上的安装方式】"
Write-Host "  cd ai"
Write-Host "  python -m venv .venv"
Write-Host "  .venv\Scripts\activate"
Write-Host "  python -m pip install --no-index --find-links ..\vendor\py -r requirements.txt"
Write-Host ""
Write-Host "  cd ..\web"
Write-Host "  mvn -o -Dmaven.repo.local=..\vendor\m2 -DskipTests package"
Write-Host ""
Write-Host "  set TORCH_HOME=..\vendor\torch_cache"
Write-Host "  python -m uvicorn service.main:app --host 127.0.0.1 --port 8001"
Write-Host ""
Write-Host "提示：vendor 目录体积较大，不要提交到仓库（已在 .gitignore 中排除）。"
