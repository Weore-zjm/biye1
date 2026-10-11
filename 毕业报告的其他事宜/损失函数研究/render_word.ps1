# 使用本机Word或WPS只读打开研究报告，导出PDF以检查分页、表格和长公式。
# 仅关闭本脚本打开的文档，不操作用户已有文档。
param([string]$ReportDirectory = $PSScriptRoot, [ValidateSet('Word', 'WPS')][string]$Engine = 'WPS')
$ErrorActionPreference = 'Stop'
$reportPath = Join-Path $ReportDirectory '电子鼻漂移补偿_论文损失分析与定制方案.docx'
$previewPath = Join-Path $ReportDirectory '电子鼻漂移补偿_论文损失分析与定制方案.pdf'
$wordInstance = $null
$reportDocument = $null
try {
    $programId = if ($Engine -eq 'WPS') { 'KWPS.Application' } else { 'Word.Application' }
    $wordInstance = New-Object -ComObject $programId
    $reportDocument = $wordInstance.Documents.Open($reportPath, $false, $true)
    $reportDocument.Repaginate()
    # 17为Word的PDF固定版式导出格式，不会改变原始docx。
    $reportDocument.ExportAsFixedFormat($previewPath, 17)
    Write-Output $previewPath
}
finally {
    if ($null -ne $reportDocument) {
        $reportDocument.Close(0)
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($reportDocument)
    }
    if ($null -ne $wordInstance) {
        # WPS可能复用用户现有实例，不退出应用；只释放接口。
        if ($Engine -eq 'Word') { $wordInstance.Quit() }
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($wordInstance)
    }
}
