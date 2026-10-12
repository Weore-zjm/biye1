param(
    [ValidateSet('all', 'long_term', 'board_time', 'transfer', 'lab_calibrations')]
    [string]$Dataset = 'all'
)

$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot '数据集文件'

function Get-ExpectedFile {
    param(
        [string]$Group,
        [string]$FileName
    )

    $directory = Join-Path $root $Group
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
    return Join-Path $directory $FileName
}

function Get-PublicDatasetFile {
    param(
        [string]$Name,
        [string]$Url,
        [string]$Target,
        [string]$ExpectedMd5
    )

    if (Test-Path -LiteralPath $Target) {
        $currentMd5 = (Get-FileHash -LiteralPath $Target -Algorithm MD5).Hash.ToLowerInvariant()
        if ($currentMd5 -eq $ExpectedMd5.ToLowerInvariant()) {
            Write-Host "[已存在并通过校验] $Name"
            return
        }
        throw "文件已存在但MD5不一致，请人工检查：$Target"
    }

    Write-Host "[开始下载] $Name"
    & curl.exe -L --fail --retry 3 --retry-all-errors --connect-timeout 30 --output $Target $Url
    if ($LASTEXITCODE -ne 0) {
        if ((Test-Path -LiteralPath $Target) -and ((Get-Item -LiteralPath $Target).Length -eq 0)) {
            Remove-Item -LiteralPath $Target -Force
        }
        throw "下载失败：${Name}。请检查网络或直接打开同目录中的official_page.url。"
    }

    $actualMd5 = (Get-FileHash -LiteralPath $Target -Algorithm MD5).Hash.ToLowerInvariant()
    if ($actualMd5 -ne $ExpectedMd5.ToLowerInvariant()) {
        throw "MD5校验失败：${Name}；期望${ExpectedMd5}，实际${actualMd5}"
    }
    Write-Host "[下载并校验完成] $Name"
}

if ($Dataset -in @('all', 'long_term')) {
    $parameters = @{
        Name = '12个月电子鼻长期漂移数据'
        Url = 'https://zenodo.org/records/15681119/files/Dataset.zip?download=1'
        Target = Get-ExpectedFile 'zenodo_long_term_12_months' 'Dataset.zip'
        ExpectedMd5 = '9937678cac4118c53287276009172a74'
    }
    Get-PublicDatasetFile @parameters
}

if ($Dataset -in @('all', 'board_time')) {
    $parameters = @{
        Name = '电子鼻板间与时间漂移数据'
        Url = 'https://zenodo.org/records/13854443/files/E-nose%20drift%20analysis%20dataset.rar?download=1'
        Target = Get-ExpectedFile 'zenodo_board_time_drift' 'E-nose drift analysis dataset.rar'
        ExpectedMd5 = 'bba2d8537aef4617acfc3598a6bb86db'
    }
    Get-PublicDatasetFile @parameters
}

if ($Dataset -in @('all', 'transfer')) {
    $parameters = @{
        Name = 'MOS气体传感器迁移学习数据'
        Url = 'https://zenodo.org/records/6821340/files/fullData.mat?download=1'
        Target = Get-ExpectedFile 'zenodo_transfer_learning' 'fullData.mat'
        ExpectedMd5 = '6ce3fefe1852219e1a66b3fcc24db045'
    }
    Get-PublicDatasetFile @parameters
}

if ($Dataset -in @('all', 'lab_calibrations')) {
    $firstParameters = @{
        Name = '一年前标定数据'
        Url = 'https://zenodo.org/records/15423482/files/Zenodo_First_Calibration.mat?download=1'
        Target = Get-ExpectedFile 'zenodo_lab_calibrations_1year' 'Zenodo_First_Calibration.mat'
        ExpectedMd5 = '0205135ec71cf52c9b33fe1215d61cd5'
    }
    Get-PublicDatasetFile @firstParameters

    $secondParameters = @{
        Name = '一年后标定数据'
        Url = 'https://zenodo.org/records/15423482/files/Zenodo_Second_Calibration.mat?download=1'
        Target = Get-ExpectedFile 'zenodo_lab_calibrations_1year' 'Zenodo_Second_Calibration.mat'
        ExpectedMd5 = 'e0b15cfb6d3fffdefd3ac76ebdec379a'
    }
    Get-PublicDatasetFile @secondParameters
}

Write-Host '所选数据集处理完毕。Mendeley合成数据没有稳定的公开直链，请使用official_page.url手动下载。'


