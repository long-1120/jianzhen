<#
.SYNOPSIS
    准备「AI 生成图像检测与生成模型溯源」所需的数据集。

.DESCRIPTION
    本脚本不会自动下载数据：公开数据集的使用需人工确认许可条款，
    因此这里只打印获取指引，并在目标目录下创建整理用的子目录。
    下载完成后，请按脚本末尾打印的目录结构把图片归档到对应子目录。

.PARAMETER Target
    数据根目录，默认位于 ai/data/raw。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\download_data.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\scripts\download_data.ps1 -Target D:\datasets\jianzhen
#>

[CmdletBinding()]
param(
    [string]$Target = "$PSScriptRoot\..\ai\data\raw"
)

Write-Host ""
Write-Host "================================================" -ForegroundColor Cyan
Write-Host "  鉴真 · 数据集准备指引" -ForegroundColor Cyan
Write-Host "================================================" -ForegroundColor Cyan
Write-Host "本脚本不会自动下载数据，请按下述指引手动获取。" -ForegroundColor Yellow
Write-Host "下载前请先阅读数据集许可，确认仅用于学习与研究用途。" -ForegroundColor Yellow
Write-Host ""

# ---------------------------------------------------------------------------
# 一、GenImage
# ---------------------------------------------------------------------------
Write-Host "[1/3] GenImage" -ForegroundColor Green
Write-Host "  用途：生成模型溯源的主数据集，覆盖 SD1.5、SDXL、Midjourney 等多个生成器。"
Write-Host "  获取：在 GitHub 搜索仓库关键词 GenImage-Dataset。"
Write-Host "        仓库 README 中提供数据集下载链接（Hugging Face / 网盘等）。"
Write-Host "  说明：数据集体积较大，建议只下载项目实际需要的生成器子集。"
Write-Host "  注意：请遵循仓库的数据许可，不得二次分发原始图片。"
Write-Host ""

# ---------------------------------------------------------------------------
# 二、CIFAKE
# ---------------------------------------------------------------------------
Write-Host "[2/3] CIFAKE" -ForegroundColor Green
Write-Host "  用途：快速跑通训练与评估流程的小尺寸数据集。"
Write-Host "  获取：在 Kaggle 搜索 CIFAKE Real and AI-Generated Synthetic Images。"
Write-Host "        该数据集包含真实图与生成图两类，规模适中、下载方便。"
Write-Host "  说明：图片为 32x32 小图，适合做基线验证，不适合作为最终效果展示。"
Write-Host "  注意：使用 Kaggle 账号登录并接受数据集的使用条款。"
Write-Host ""

# ---------------------------------------------------------------------------
# 三、DCASE 或公开赛事数据
# ---------------------------------------------------------------------------
Write-Host "[3/3] DCASE 或公开赛事数据" -ForegroundColor Green
Write-Host "  用途：补充多样性，验证模型在不同来源上的泛化能力。"
Write-Host "  获取：前往 DCASE 官方站点查看当年任务与数据下载页；"
Write-Host "        或检索公开的图像取证 / 生成图检测赛事数据（如各类 AI 生成图检测挑战赛）。"
Write-Host "  说明：下载前先确认数据模态与任务设定是否与「静态图像检测」匹配，"
Write-Host "        不匹配的数据不要混入训练集。"
Write-Host "  注意：赛事数据通常只允许在比赛期间使用，请自行核对许可与时效。"
Write-Host ""

# ---------------------------------------------------------------------------
# 整理后的目录结构
# ---------------------------------------------------------------------------
Write-Host "整理后的目录结构（示例）：" -ForegroundColor Cyan
Write-Host ""
Write-Host "  ai/data/raw/"
Write-Host "  ├─ real/          真实拍摄图片（相机拍摄、ImageNet 等）"
Write-Host "  ├─ sd15/          Stable Diffusion 1.5 生成图"
Write-Host "  ├─ sdxl/          Stable Diffusion XL 生成图"
Write-Host "  └─ midjourney/    Midjourney 生成图"
Write-Host ""
Write-Host "建议：各子目录图片数量尽量均衡，文件名不要包含个人信息；" -ForegroundColor Yellow
Write-Host "      支持 jpg / jpeg / png / webp，单张建议不超过 32MB（上传上限）。" -ForegroundColor Yellow
Write-Host ""

# ---------------------------------------------------------------------------
# 创建目录
# ---------------------------------------------------------------------------
Write-Host "正在准备目标目录：$Target" -ForegroundColor Cyan

if (-not (Test-Path -LiteralPath $Target)) {
    New-Item -ItemType Directory -Path $Target -Force | Out-Null
    Write-Host "  [创建] $Target" -ForegroundColor Green
} else {
    Write-Host "  [存在] $Target"
}

$subDirs = @("real", "sd15", "sdxl", "midjourney")
foreach ($name in $subDirs) {
    $path = Join-Path -Path $Target -ChildPath $name
    if (Test-Path -LiteralPath $path) {
        Write-Host "  [存在] $path"
    } else {
        New-Item -ItemType Directory -Path $path -Force | Out-Null
        Write-Host "  [创建] $path" -ForegroundColor Green
    }
}

Write-Host ""
Write-Host "目录准备完成。把下载好的图片分别放入上述子目录即可开始训练。" -ForegroundColor Green
Write-Host ""
